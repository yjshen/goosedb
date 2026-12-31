// Copyright 2026 GooseDB Developers
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Tile reductions into the same fixed-width columns used by ordinary aggregation.
//! All kernels operate directly on registers and preallocated group state.

use goose_ir::DataType;

use crate::operators::hash_agg::numeric::NumericAcc;
use crate::operators::hash_agg::numeric::wide_decimal::SMALL_DECIMAL_GROUPS as SMALL_GROUP_LIMIT;
use crate::operators::hash_agg::numeric::wide_decimal::add_extreme;
use crate::operators::hash_agg::numeric::wide_decimal::add_sum;
use crate::operators::hash_agg::slot::typed::TypedAccCol;
use crate::operators::hash_agg::slot::typed::encode_u64_extremum;
use crate::operators::hash_agg::slot::typed::update_float_extremum;
use crate::operators::hash_agg::slot::typed::update_integer_extremum;
use crate::operators::hash_agg::slot::update::sum_wide_slice;
use crate::primitives::hash::DEFAULT_HASH_SEED;
use crate::primitives::hash::hash_mix64;
use crate::primitives::lane_ir::Reg;
use crate::primitives::lane_ir::TILE_LANES;
use crate::primitives::lane_ir::TileRegisterFile;
use crate::primitives::lane_ir::tile_mask_for_len;
use crate::primitives::open_addr::OpenAddrTable;
use crate::primitives::open_addr::OpenAddrTable64;
use crate::primitives::open_addr::OpenAddrTable128;
use crate::primitives::open_addr::ProbeInput;
pub use crate::primitives::scatter_agg_acc::PrimitiveAccSpec;
pub use crate::primitives::scatter_agg_acc::PrimitiveAccTable;
pub use crate::primitives::scatter_agg_acc::required_arg_lane_type;
use crate::primitives::span::Wide128;
use crate::primitives::span::Wide192;

/// Independent sums break the dependency chain when consecutive lanes target one group.
const PARTIALS: usize = 4;

#[derive(Clone, Copy)]
enum Groups<'a> {
    Global(u64),
    Scatter {
        lanes: &'a [u8],
        gids: &'a [u32],
        mask: u64,
    },
    Runs {
        lanes: &'a [u8],
        runs: &'a [SegmentedRun64],
        gids: &'a [u32],
    },
}

impl Groups<'_> {
    #[inline]
    fn dense_global(self, valid: u64) -> bool {
        matches!(self, Self::Global(mask) if (mask & valid) == u64::MAX)
    }

    #[inline]
    fn count(self, counts: &mut [u64], valid: u64) {
        match self {
            Self::Global(mask) => counts[0] += u64::from((mask & valid).count_ones()),
            Self::Scatter { lanes, gids, mask } => {
                if mask & valid != mask {
                    for (&lane, &g) in lanes.iter().zip(gids) {
                        counts[g as usize] += (valid >> lane) & 1;
                    }
                } else if counts.len() <= SMALL_GROUP_LIMIT {
                    let mut partials = [[0u64; PARTIALS]; SMALL_GROUP_LIMIT];
                    for (pos, &g) in gids.iter().enumerate() {
                        partials[g as usize][pos % PARTIALS] += 1;
                    }
                    for (count, parts) in counts.iter_mut().zip(partials) {
                        *count += parts.into_iter().sum::<u64>();
                    }
                } else {
                    for &g in gids {
                        counts[g as usize] += 1;
                    }
                }
            }
            Self::Runs { lanes, runs, gids } => {
                for (run, &g) in runs.iter().zip(gids) {
                    counts[g as usize] += if valid == u64::MAX {
                        u64::from(run.end - run.start)
                    } else {
                        lanes[run.start as usize..run.end as usize]
                            .iter()
                            .map(|&lane| (valid >> lane) & 1)
                            .sum::<u64>()
                    };
                }
            }
        }
    }

    /// Dispatch once per column. Global and clustered inputs keep the current
    /// value and its validity, flags or count in registers for the entire run.
    #[inline]
    fn update<T: Copy, U: Copy>(
        self,
        valid: u64,
        values: &mut [T],
        aux: &mut [U],
        mut step: impl FnMut(&mut [T], &mut [U], usize, usize),
    ) {
        match self {
            Self::Global(mask) => {
                let mut active = valid & mask;
                let mut value = [values[0]];
                let mut state = [aux[0]];
                if active == u64::MAX {
                    for lane in 0..TILE_LANES {
                        step(&mut value, &mut state, 0, lane);
                    }
                } else {
                    while active != 0 {
                        let lane = active.trailing_zeros() as usize;
                        step(&mut value, &mut state, 0, lane);
                        active &= active - 1;
                    }
                }
                values[0] = value[0];
                aux[0] = state[0];
            }
            Self::Scatter { lanes, gids, mask } => {
                if mask & valid == mask {
                    for (&lane, &g) in lanes.iter().zip(gids) {
                        step(values, aux, g as usize, lane as usize);
                    }
                } else {
                    for (&lane, &g) in lanes.iter().zip(gids) {
                        if (valid >> lane) & 1 != 0 {
                            step(values, aux, g as usize, lane as usize);
                        }
                    }
                }
            }
            Self::Runs { lanes, runs, gids } => {
                for (run, &g) in runs.iter().zip(gids) {
                    let group = g as usize;
                    let mut value = [values[group]];
                    let mut state = [aux[group]];
                    for &lane in &lanes[run.start as usize..run.end as usize] {
                        if (valid >> lane) & 1 != 0 {
                            step(&mut value, &mut state, 0, lane as usize);
                        }
                    }
                    values[group] = value[0];
                    aux[group] = state[0];
                }
            }
        }
    }
}

/// A reduction of one immutable register for this tile and group assignment.
/// SUM and AVG can commit the same contribution independently, even if the
/// prior SUM is close to its overflow boundary.
enum DecimalDelta {
    Dense(i64),
    DenseWide(Wide192),
    Small {
        sums: [i128; SMALL_GROUP_LIMIT],
        counts: [u64; SMALL_GROUP_LIMIT],
    },
    SmallWide {
        sums: [Wide192; SMALL_GROUP_LIMIT],
        counts: [u64; SMALL_GROUP_LIMIT],
    },
}

impl DecimalDelta {
    /// A narrow SUM must observe overflow of any prefix, even when later
    /// lanes cancel it. Reject an unproven update before changing the state.
    #[inline]
    fn try_commit(&self, state: &mut NumericAcc, num_groups: usize) -> bool {
        match (self, state) {
            (Self::Dense(delta), NumericAcc::DecimalSum { sums, flags }) => {
                if sums[0].unsigned_abs() > (i128::MAX - i128::from(i64::MAX)) as u128 {
                    return false;
                }
                add_sum(&mut sums[0], &mut flags[0], i128::from(*delta));
            }
            (Self::Dense(delta), NumericAcc::DecimalLimbs { totals, counts, .. }) => {
                totals[0].add_i64(*delta);
                counts[0] += TILE_LANES as u64;
            }
            (Self::DenseWide(delta), NumericAcc::DecimalLimbs { totals, counts, .. }) => {
                totals[0].merge(*delta);
                counts[0] += TILE_LANES as u64;
            }
            (Self::Small { sums, counts }, state) => {
                if !state.can_commit_small_deltas(num_groups, sums, counts, i64::MAX as u128) {
                    return false;
                }
                state.commit_small_deltas(num_groups, sums, counts);
            }
            (
                Self::SmallWide { sums, counts: seen },
                NumericAcc::DecimalLimbs { totals, counts, .. },
            ) => {
                for g in 0..num_groups {
                    if seen[g] != 0 {
                        totals[g].merge(sums[g]);
                        counts[g] += seen[g];
                    }
                }
            }
            _ => return false,
        }
        true
    }
}

#[inline]
fn decimal_tile(
    groups: Groups<'_>,
    num_groups: usize,
    valid: u64,
    lo: &[u64; TILE_LANES],
    hi: &[i64; TILE_LANES],
) -> Option<DecimalDelta> {
    // Bound the sum of absolute coefficients in any one group by i64::MAX.
    const LIMIT: u64 = i64::MAX as u64 / TILE_LANES as u64;
    // LIMIT is a low-bit mask. Fold the sign-extension check and every
    // out-of-range bit into one word so the dense scan can vectorize.
    const { assert!(TILE_LANES.is_power_of_two()) }
    let excess = |lane: usize| {
        let word = lo[lane] as i64;
        ((hi[lane] ^ (word >> 63)) as u64) | (word.unsigned_abs() & !LIMIT)
    };
    let dense_small = || (0..TILE_LANES).fold(0u64, |bits, lane| bits | excess(lane)) == 0;
    if groups.dense_global(valid) {
        if dense_small() {
            let subtotal = lo.iter().map(|&v| v as i64).sum::<i64>();
            return Some(DecimalDelta::Dense(subtotal));
        }
        let mut subtotal = Wide192::ZERO;
        for lane in 0..TILE_LANES {
            subtotal.add_wide128(Wide128 {
                lo: lo[lane],
                hi: hi[lane],
            });
        }
        return Some(DecimalDelta::DenseWide(subtotal));
    }
    let Groups::Scatter { lanes, gids, mask } = groups else {
        return None;
    };
    if num_groups > SMALL_GROUP_LIMIT || mask & valid != mask {
        return None;
    }

    let mut seen = [0u64; SMALL_GROUP_LIMIT];
    let fits = if lanes.len() == TILE_LANES {
        dense_small()
    } else {
        lanes.iter().all(|&lane| excess(lane as usize) == 0)
    };
    if fits {
        let mut partials = [[0i64; PARTIALS]; SMALL_GROUP_LIMIT];
        for (pos, (&lane, &g)) in lanes.iter().zip(gids).enumerate() {
            partials[g as usize][pos % PARTIALS] += lo[lane as usize] as i64;
            seen[g as usize] += 1;
        }
        let sums = partials.map(|parts| i128::from(parts.into_iter().sum::<i64>()));
        return Some(DecimalDelta::Small { sums, counts: seen });
    }
    let mut sums = [Wide192::ZERO; SMALL_GROUP_LIMIT];
    for (&lane, &g) in lanes.iter().zip(gids) {
        let lane = lane as usize;
        sums[g as usize].add_wide128(Wide128 {
            lo: lo[lane],
            hi: hi[lane],
        });
        seen[g as usize] += 1;
    }
    Some(DecimalDelta::SmallWide { sums, counts: seen })
}

// Specialize the shared column loop once per group destination.
#[inline(always)]
fn reduce(
    accs: &mut PrimitiveAccTable,
    arg_regs: &[Option<Reg>],
    regs: &TileRegisterFile,
    groups: Groups<'_>,
) {
    let (mut decimal_reg, mut delta) = (None, None);
    let columns = &mut accs.columns;
    debug_assert_eq!(columns.cols.len(), arg_regs.len());
    for ((col, spec), &arg) in columns
        .cols
        .iter_mut()
        .zip(columns.specs.iter())
        .zip(arg_regs)
    {
        if let TypedAccCol::Count(counts) = col {
            // A filtered COUNT(*) has a predicate register. Only unrestricted
            // COUNT(*) has no register, even when the whole file is empty.
            groups.count(counts, arg.map_or(u64::MAX, |r| regs.valid[r.0 as usize]));
            continue;
        }
        let r = arg.expect("aggregate requires an argument register").0 as usize;
        let valid = regs.valid[r];
        if valid == 0 {
            continue;
        }
        let lo = &regs.lo[r];
        let decimal = |lane: usize| Wide128 {
            lo: lo[lane],
            hi: regs.hi[r][lane],
        };
        match col {
            TypedAccCol::SumI64 { sums, has_val } => {
                let unsigned = spec.output_type == DataType::UInt64;
                let widen = |bits: u64| {
                    if unsigned {
                        i128::from(bits)
                    } else {
                        i128::from(bits as i64)
                    }
                };
                if groups.dense_global(valid) {
                    let total = if unsigned {
                        sum_wide_slice(lo, i128::from)
                    } else {
                        sum_wide_slice(lo, |v| i128::from(v as i64))
                    };
                    sums[0] = sums[0].saturating_add(total);
                    has_val[0] = 1;
                } else {
                    groups.update(valid, sums, has_val, |sums, has_val, g, lane| {
                        sums[g] = sums[g].saturating_add(widen(lo[lane]));
                        has_val[g] = 1;
                    });
                }
            }
            TypedAccCol::SumF64 { sums, has_val } => {
                groups.update(valid, sums, has_val, |sums, has_val, g, lane| {
                    sums[g] += f64::from_bits(lo[lane]);
                    has_val[g] = 1;
                });
            }
            TypedAccCol::Avg { sums, counts } => {
                groups.update(valid, sums, counts, |sums, counts, g, lane| {
                    sums[g] += f64::from_bits(lo[lane]);
                    counts[g] += 1;
                });
            }
            TypedAccCol::Numeric(NumericAcc::IntAvg { sums, counts }) => {
                // UInt8..UInt32 lanes also fit in i64. UInt64 AVG is lowered to F64.
                if groups.dense_global(valid) {
                    sums[0] = sums[0].wrapping_add(sum_wide_slice(lo, |v| i128::from(v as i64)));
                    counts[0] += TILE_LANES as u64;
                } else {
                    groups.update(valid, sums, counts, |sums, counts, g, lane| {
                        sums[g] = sums[g].wrapping_add(i128::from(lo[lane] as i64));
                        counts[g] += 1;
                    });
                }
            }
            TypedAccCol::Numeric(
                state @ (NumericAcc::DecimalSum { .. } | NumericAcc::DecimalLimbs { .. }),
            ) => {
                // One register includes its validity mask. The mapping from
                // lanes to groups is fixed for this invocation of reduce.
                if decimal_reg != arg {
                    delta = decimal_tile(groups, accs.num_groups, valid, lo, &regs.hi[r]);
                    decimal_reg = arg;
                }
                if let Some(delta) = &delta
                    && delta.try_commit(state, accs.num_groups)
                {
                    continue;
                }
                match state {
                    NumericAcc::DecimalSum { sums, flags } => {
                        groups.update(valid, sums, flags, |sums, flags, g, lane| {
                            add_sum(&mut sums[g], &mut flags[g], decimal(lane).to_i128());
                        });
                    }
                    NumericAcc::DecimalLimbs { totals, counts, .. } => {
                        groups.update(valid, totals, counts, |totals, counts, g, lane| {
                            totals[g].add_wide128(decimal(lane));
                            counts[g] += 1;
                        });
                    }
                    _ => unreachable!(),
                }
            }
            TypedAccCol::Numeric(NumericAcc::DecimalExtremum {
                values,
                valid: present,
                min,
            }) => {
                groups.update(valid, values, present, |values, present, g, lane| {
                    add_extreme(
                        &mut values[g],
                        &mut present[g],
                        *min,
                        decimal(lane).to_i128(),
                    );
                });
            }
            TypedAccCol::ExtremumI64 {
                vals,
                has_val,
                is_min,
            } => {
                let unsigned = spec.output_type == DataType::UInt64;
                groups.update(valid, vals, has_val, |vals, has_val, g, lane| {
                    let value = if unsigned {
                        encode_u64_extremum(lo[lane])
                    } else {
                        lo[lane] as i64
                    };
                    update_integer_extremum(vals, has_val, g, value, *is_min);
                });
            }
            TypedAccCol::ExtremumF64 {
                vals,
                has_val,
                is_min,
            } => {
                groups.update(valid, vals, has_val, |vals, has_val, g, lane| {
                    update_float_extremum(vals, has_val, g, f64::from_bits(lo[lane]), *is_min);
                });
            }
            _ => unreachable!("aggregate not admitted by PrimitiveAccSpec"),
        }
    }
}

/// Reduce the active lanes of a tile into the single global group.
#[inline]
pub fn global_reduce(
    accs: &mut PrimitiveAccTable,
    arg_regs: &[Option<Reg>],
    regs: &TileRegisterFile,
    active_mask: u64,
    tile_len: usize,
) {
    let active = active_mask & tile_mask_for_len(tile_len);
    if active != 0 {
        debug_assert!(accs.num_groups >= 1);
        reduce(accs, arg_regs, regs, Groups::Global(active));
    }
}

/// Scatter active lane values to their matching group IDs.
#[inline]
pub fn scatter_agg(
    accs: &mut PrimitiveAccTable,
    arg_regs: &[Option<Reg>],
    regs: &TileRegisterFile,
    lanes: &[u8],
    gids: &[u32],
) {
    debug_assert_eq!(lanes.len(), gids.len());
    debug_assert!(lanes.len() <= TILE_LANES);
    if lanes.is_empty() {
        return;
    }
    let mask = if lanes.len() == TILE_LANES {
        u64::MAX
    } else {
        lanes.iter().fold(0u64, |mask, &lane| mask | (1u64 << lane))
    };
    reduce(accs, arg_regs, regs, Groups::Scatter { lanes, gids, mask });
}

/// Output of [`segmented_reduce_64`] over one contiguous-key run segment.
#[derive(Clone, Copy, Debug, Default)]
pub struct SegmentedRun64 {
    pub key: u64,
    pub hash: u64,
    pub start: u8,
    pub end: u8,
    pub is_null: bool,
}

/// Side-effect-free segmented run detector for contiguous equal 64-bit keys within a
/// 64-lane tile (such as TPC-H Q18 `lineitem` clustered by `l_orderkey`).
///
/// Writes collapsed runs into pre-allocated `out_runs` and returns the number of runs.
#[inline]
pub fn segmented_reduce_64(
    keys: &[u64],
    hashes: &[u64],
    lanes: &[u8],
    key_valid_mask: Option<u64>,
    out_runs: &mut [SegmentedRun64; TILE_LANES],
) -> usize {
    let n = lanes.len();
    if n == 0 {
        return 0;
    }
    let is_null_lane =
        |lane: u8| -> bool { key_valid_mask.is_some_and(|vm| ((vm >> lane) & 1) == 0) };
    let mut num_runs = 0usize;
    let first_lane = lanes[0];
    let mut cur_null = is_null_lane(first_lane);
    let mut cur_key = keys[first_lane as usize];
    let mut cur_hash = hashes[first_lane as usize];
    let mut run_start = 0u8;

    for (pos, &lane) in lanes.iter().enumerate().take(n).skip(1) {
        let null = is_null_lane(lane);
        let k = keys[lane as usize];
        if null != cur_null || (!cur_null && k != cur_key) {
            out_runs[num_runs] = SegmentedRun64 {
                key: cur_key,
                hash: cur_hash,
                start: run_start,
                end: pos as u8,
                is_null: cur_null,
            };
            num_runs += 1;
            cur_null = null;
            cur_key = k;
            cur_hash = hashes[lane as usize];
            run_start = pos as u8;
        }
    }
    out_runs[num_runs] = SegmentedRun64 {
        key: cur_key,
        hash: cur_hash,
        start: run_start,
        end: n as u8,
        is_null: cur_null,
    };
    num_runs + 1
}

/// Applies pre-folded contiguous runs from [`segmented_reduce_64`] directly into `accs`
/// using one `group_id` per run (collapsing repeated hash probes and scatter updates).
#[inline]
pub fn scatter_segmented_runs(
    accs: &mut PrimitiveAccTable,
    arg_regs: &[Option<Reg>],
    regs: &TileRegisterFile,
    lanes: &[u8],
    runs: &[SegmentedRun64],
    run_gids: &[u32],
) {
    debug_assert_eq!(runs.len(), run_gids.len());
    if !runs.is_empty() {
        reduce(
            accs,
            arg_regs,
            regs,
            Groups::Runs {
                lanes,
                runs,
                gids: run_gids,
            },
        );
    }
}

/// Probe into existing storage first. Only distinct new groups need space.
/// On refusal, the host can replay this tile without double-counting a prefix.
/// The host admits (table bytes, accumulator capacity) before each allocation.
#[inline]
pub(super) fn probe_groups<K: Copy + Eq + Default, E>(
    table: &mut OpenAddrTable<K>,
    accs: &mut PrimitiveAccTable,
    input: ProbeInput<'_, K>,
    gids: &mut [u32],
    mut admit: impl FnMut(usize, usize) -> Result<(), E>,
) -> Result<(), E> {
    let checkpoint = table.num_groups;
    let mut offset = 0;
    loop {
        let out = table.probe_bounded(
            &input.keys[offset..],
            &input.hashes[offset..],
            input.valid_mask.map(|mask| mask >> offset),
            &mut gids[offset..],
        );
        if !out.needs_grow {
            break;
        }
        offset += out.processed;
        let bytes = table
            .approx_memory_bytes()
            .saturating_add(table.next_grow_delta_bytes());
        if let Err(err) = admit(bytes, accs.group_capacity()) {
            table.rollback_groups(checkpoint);
            return Err(err);
        }
        table.grow();
    }
    let groups = table.num_groups();
    if groups > accs.num_groups {
        if groups > accs.group_capacity()
            && let Err(err) = admit(table.approx_memory_bytes(), accs.capacity_after(groups))
        {
            table.rollback_groups(checkpoint);
            return Err(err);
        }
        accs.resize_groups(groups);
    }
    Ok(())
}

/// Borrowed tile inputs passed to [`ingest_tile_grouped_64`] and [`ingest_tile_grouped_128`].
#[derive(Clone, Copy)]
pub struct TileGroupInput<'a> {
    pub arg_regs: &'a [Option<Reg>],
    pub regs: &'a TileRegisterFile,
    pub key_reg: Reg,
    pub hash_reg: Reg,
    pub active_mask: u64,
    pub tile_len: usize,
    pub key_valid: Option<u64>,
}

/// Reduce clustered runs or scatter individual lanes into a 64-bit key table.
#[inline]
pub fn ingest_tile_grouped_64<E>(
    table: &mut OpenAddrTable64,
    accs: &mut PrimitiveAccTable,
    input: TileGroupInput<'_>,
    allow_segmented: bool,
    admit: impl FnMut(usize, usize) -> Result<(), E>,
) -> Result<(), E> {
    let TileGroupInput {
        arg_regs,
        regs,
        key_reg,
        hash_reg,
        active_mask,
        tile_len,
        key_valid,
    } = input;
    if active_mask == 0 {
        return Ok(());
    }
    let kr = key_reg.0 as usize;
    let hr = hash_reg.0 as usize;

    let mut lanes = [0u8; TILE_LANES];
    let mut n = 0usize;
    if active_mask == u64::MAX && tile_len == TILE_LANES {
        for (i, slot) in lanes.iter_mut().enumerate() {
            *slot = i as u8;
        }
        n = TILE_LANES;
    } else {
        let mut m = active_mask;
        while m != 0 {
            lanes[n] = m.trailing_zeros() as u8;
            n += 1;
            m &= m - 1;
        }
    }

    // Check if the tile has clustered equal consecutive keys (fast 8-lane sample).
    let use_segmented = allow_segmented && n >= 8 && {
        let keys = &regs.lo[kr];
        let mut eq = 0usize;
        let sample = n.min(16);
        for p in 1..sample {
            if keys[lanes[p] as usize] == keys[lanes[p - 1] as usize] {
                eq += 1;
            }
        }
        eq * 2 >= sample - 1
    };

    if use_segmented {
        let mut runs = [SegmentedRun64::default(); TILE_LANES];
        let num_runs = segmented_reduce_64(
            &regs.lo[kr],
            &regs.lo[hr],
            &lanes[..n],
            key_valid,
            &mut runs,
        );
        let mut run_keys = [0u64; TILE_LANES];
        let mut run_hashes = [0u64; TILE_LANES];
        let mut run_valid_mask = 0u64;
        let mut any_null = false;
        for (i, run) in runs[..num_runs].iter().enumerate() {
            run_keys[i] = run.key;
            run_hashes[i] = if run.is_null {
                0
            } else if run.hash != 0 {
                run.hash
            } else {
                hash_mix64(run.key, DEFAULT_HASH_SEED)
            };
            if !run.is_null {
                run_valid_mask |= 1u64 << i;
            } else {
                any_null = true;
            }
        }
        let mut run_gids = [0u32; TILE_LANES];
        probe_groups(
            table,
            accs,
            ProbeInput {
                keys: &run_keys[..num_runs],
                hashes: &run_hashes[..num_runs],
                valid_mask: any_null.then_some(run_valid_mask),
            },
            &mut run_gids[..num_runs],
            admit,
        )?;
        scatter_segmented_runs(
            accs,
            arg_regs,
            regs,
            &lanes[..n],
            &runs[..num_runs],
            &run_gids[..num_runs],
        );
        return Ok(());
    }

    // Standard scatter path: probe flat open-addressing table and scatter-reduce.
    let mut gids = [0u32; TILE_LANES];
    if n == TILE_LANES && active_mask == u64::MAX {
        let vmask = key_valid.and_then(|kv| (kv != u64::MAX).then_some(kv));
        probe_groups(
            table,
            accs,
            ProbeInput {
                keys: &regs.lo[kr],
                hashes: &regs.lo[hr],
                valid_mask: vmask,
            },
            &mut gids,
            admit,
        )?;
    } else {
        let mut tile_keys = [0u64; TILE_LANES];
        let mut tile_hashes = [0u64; TILE_LANES];
        let mut tile_valid_mask = 0u64;
        let mut any_null = false;
        for i in 0..n {
            let lane = lanes[i] as usize;
            tile_keys[i] = regs.lo[kr][lane];
            tile_hashes[i] = regs.lo[hr][lane];
            if let Some(kv) = key_valid {
                if ((kv >> lane) & 1) != 0 {
                    tile_valid_mask |= 1u64 << i;
                } else {
                    any_null = true;
                }
            }
        }
        probe_groups(
            table,
            accs,
            ProbeInput {
                keys: &tile_keys[..n],
                hashes: &tile_hashes[..n],
                valid_mask: any_null.then_some(tile_valid_mask),
            },
            &mut gids[..n],
            admit,
        )?;
    }
    scatter_agg(accs, arg_regs, regs, &lanes[..n], &gids[..n]);
    Ok(())
}

/// Fused single-pass grouped ingestion over one 64-lane tile for `OpenAddrTable128`.
#[inline]
pub fn ingest_tile_grouped_128<E>(
    table: &mut OpenAddrTable128,
    accs: &mut PrimitiveAccTable,
    input: TileGroupInput<'_>,
    admit: impl FnMut(usize, usize) -> Result<(), E>,
) -> Result<(), E> {
    let TileGroupInput {
        arg_regs,
        regs,
        key_reg,
        hash_reg,
        active_mask,
        tile_len,
        key_valid,
    } = input;
    if active_mask == 0 {
        return Ok(());
    }
    let kr = key_reg.0 as usize;
    let hr = hash_reg.0 as usize;

    let mut lanes = [0u8; TILE_LANES];
    let mut n = 0usize;
    let mut tile_keys = [Wide128::ZERO; TILE_LANES];
    let mut tile_hashes = [0u64; TILE_LANES];
    let mut tile_valid_mask = 0u64;
    let mut any_null = false;

    if active_mask == u64::MAX && tile_len == TILE_LANES {
        for i in 0..TILE_LANES {
            lanes[i] = i as u8;
            tile_keys[i] = Wide128 {
                lo: regs.lo[kr][i],
                hi: regs.hi[kr][i],
            };
            tile_hashes[i] = regs.lo[hr][i];
        }
        n = TILE_LANES;
        if let Some(kv) = key_valid {
            tile_valid_mask = kv;
            any_null = kv != u64::MAX;
        }
    } else {
        let mut m = active_mask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            lanes[n] = lane as u8;
            tile_keys[n] = Wide128 {
                lo: regs.lo[kr][lane],
                hi: regs.hi[kr][lane],
            };
            tile_hashes[n] = regs.lo[hr][lane];
            if let Some(kv) = key_valid {
                if ((kv >> lane) & 1) != 0 {
                    tile_valid_mask |= 1u64 << n;
                } else {
                    any_null = true;
                }
            }
            n += 1;
            m &= m - 1;
        }
    }

    let mut gids = [0u32; TILE_LANES];
    probe_groups(
        table,
        accs,
        ProbeInput {
            keys: &tile_keys[..n],
            hashes: &tile_hashes[..n],
            valid_mask: any_null.then_some(tile_valid_mask),
        },
        &mut gids[..n],
        admit,
    )?;
    scatter_agg(accs, arg_regs, regs, &lanes[..n], &gids[..n]);
    Ok(())
}
