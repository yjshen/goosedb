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

//! Shared `rkyv` serialization adapters for portable integer widths, duplicate-free maps,
//! and logical-only AST variants that must never cross the physical wire boundary.

pub use goose_common::rkyv_ext::SkipTrue;
pub use goose_common::rkyv_ext::UniqueBTreeMap;
pub use goose_common::rkyv_ext::UniqueBTreeSet;
pub use goose_common::rkyv_ext::UsizeAsU64;
pub use goose_common::rkyv_ext::WireDecodeError;
use rkyv::Place;
use rkyv::rancor::Fallible;
use rkyv::rancor::Source;
use rkyv::with::ArchiveWith;
use rkyv::with::DeserializeWith;
use rkyv::with::SerializeWith;

/// Marker adapter for logical-only AST payloads (such as subquery plans) that may be present
/// in an in-memory `Expr` enum but are rejected when deserializing physical expressions.
pub struct UnserializableLogical;

impl<T> ArchiveWith<T> for UnserializableLogical {
    type Archived = ();
    type Resolver = ();

    fn resolve_with(_: &T, _: Self::Resolver, out: Place<Self::Archived>) {
        out.write(());
    }
}

impl<T, S: Fallible + ?Sized> SerializeWith<T, S> for UnserializableLogical {
    fn serialize_with(_: &T, _: &mut S) -> Result<Self::Resolver, S::Error> {
        Ok(())
    }
}

impl<T, D> DeserializeWith<(), T, D> for UnserializableLogical
where
    D: Fallible + ?Sized,
    D::Error: Source,
{
    fn deserialize_with(_: &(), _: &mut D) -> Result<T, D::Error> {
        Err(D::Error::new(WireDecodeError(
            "Unresolved subquery in physical expression",
        )))
    }
}

/// `rkyv` wrapper for recursive `Box<T>` fields (such as `PhysicalPlan` children) that grows the
/// stack dynamically via `stacksafe` during serialization, bytecheck, and deserialization.
pub struct StackSafeBox;

#[repr(transparent)]
#[derive(rkyv::Portable)]
pub struct ArchivedStackSafeBox<T: rkyv::Archive>(pub rkyv::boxed::ArchivedBox<T::Archived>);

impl<T: rkyv::Archive> ArchiveWith<Box<T>> for StackSafeBox {
    type Archived = ArchivedStackSafeBox<T>;
    type Resolver = rkyv::boxed::BoxResolver;

    fn resolve_with(field: &Box<T>, resolver: Self::Resolver, out: Place<Self::Archived>) {
        // SAFETY: `ArchivedStackSafeBox` is `#[repr(transparent)]` over `ArchivedBox<T::Archived>`.
        let inner = unsafe { out.cast_unchecked::<rkyv::boxed::ArchivedBox<T::Archived>>() };
        rkyv::boxed::ArchivedBox::resolve_from_ref(field.as_ref(), resolver, inner);
    }
}

impl<T, S> SerializeWith<Box<T>, S> for StackSafeBox
where
    T: rkyv::Serialize<S>,
    S: Fallible + rkyv::ser::Writer + ?Sized,
{
    #[stacksafe::stacksafe]
    fn serialize_with(field: &Box<T>, serializer: &mut S) -> Result<Self::Resolver, S::Error> {
        rkyv::boxed::ArchivedBox::serialize_from_ref(field.as_ref(), serializer)
    }
}

impl<T, D> DeserializeWith<ArchivedStackSafeBox<T>, Box<T>, D> for StackSafeBox
where
    T: rkyv::Archive,
    T::Archived: rkyv::Deserialize<T, D>,
    D: Fallible + ?Sized,
    D::Error: Source,
{
    #[stacksafe::stacksafe]
    fn deserialize_with(
        field: &ArchivedStackSafeBox<T>,
        deserializer: &mut D,
    ) -> Result<Box<T>, D::Error> {
        <rkyv::boxed::ArchivedBox<T::Archived> as rkyv::Deserialize<Box<T>, D>>::deserialize(
            &field.0,
            deserializer,
        )
    }
}

#[stacksafe::stacksafe]
fn check_archived_box<T, C>(
    value: *const rkyv::boxed::ArchivedBox<T::Archived>,
    context: &mut C,
) -> Result<(), C::Error>
where
    T: rkyv::Archive,
    rkyv::boxed::ArchivedBox<T::Archived>: rkyv::bytecheck::CheckBytes<C>,
    C: Fallible + ?Sized,
{
    unsafe {
        <rkyv::boxed::ArchivedBox<T::Archived> as rkyv::bytecheck::CheckBytes<C>>::check_bytes(
            value, context,
        )
    }
}

unsafe impl<T, C> rkyv::bytecheck::CheckBytes<C> for ArchivedStackSafeBox<T>
where
    T: rkyv::Archive,
    rkyv::boxed::ArchivedBox<T::Archived>: rkyv::bytecheck::CheckBytes<C>,
    C: Fallible + ?Sized,
{
    unsafe fn check_bytes(value: *const Self, context: &mut C) -> Result<(), C::Error> {
        check_archived_box::<T, C>(value.cast(), context)
    }
}

/// `rkyv` wrapper for recursive `Vec<T>` fields (such as `ExecutionProfileNode::children`) that
/// grows the stack dynamically via `stacksafe` during serialization, bytecheck, and deserialization.
pub struct StackSafeVec;

#[repr(transparent)]
#[derive(rkyv::Portable)]
pub struct ArchivedStackSafeVec<T: rkyv::Archive>(pub rkyv::vec::ArchivedVec<T::Archived>);

impl<T: rkyv::Archive> ArchiveWith<Vec<T>> for StackSafeVec {
    type Archived = ArchivedStackSafeVec<T>;
    type Resolver = rkyv::vec::VecResolver;

    fn resolve_with(field: &Vec<T>, resolver: Self::Resolver, out: Place<Self::Archived>) {
        // SAFETY: `ArchivedStackSafeVec` is `#[repr(transparent)]` over `ArchivedVec<T::Archived>`.
        let inner = unsafe { out.cast_unchecked::<rkyv::vec::ArchivedVec<T::Archived>>() };
        rkyv::vec::ArchivedVec::resolve_from_slice(field.as_slice(), resolver, inner);
    }
}

impl<T, S> SerializeWith<Vec<T>, S> for StackSafeVec
where
    T: rkyv::Serialize<S>,
    S: Fallible + rkyv::ser::Writer + rkyv::ser::Allocator + ?Sized,
{
    #[stacksafe::stacksafe]
    fn serialize_with(field: &Vec<T>, serializer: &mut S) -> Result<Self::Resolver, S::Error> {
        rkyv::vec::ArchivedVec::serialize_from_slice(field.as_slice(), serializer)
    }
}

impl<T, D> DeserializeWith<ArchivedStackSafeVec<T>, Vec<T>, D> for StackSafeVec
where
    T: rkyv::Archive,
    T::Archived: rkyv::Deserialize<T, D>,
    D: Fallible + ?Sized,
    D::Error: Source,
{
    #[stacksafe::stacksafe]
    fn deserialize_with(
        field: &ArchivedStackSafeVec<T>,
        deserializer: &mut D,
    ) -> Result<Vec<T>, D::Error> {
        <rkyv::vec::ArchivedVec<T::Archived> as rkyv::Deserialize<Vec<T>, D>>::deserialize(
            &field.0,
            deserializer,
        )
    }
}

#[stacksafe::stacksafe]
fn check_archived_vec<T, C>(
    value: *const rkyv::vec::ArchivedVec<T::Archived>,
    context: &mut C,
) -> Result<(), C::Error>
where
    T: rkyv::Archive,
    rkyv::vec::ArchivedVec<T::Archived>: rkyv::bytecheck::CheckBytes<C>,
    C: Fallible + ?Sized,
{
    unsafe {
        <rkyv::vec::ArchivedVec<T::Archived> as rkyv::bytecheck::CheckBytes<C>>::check_bytes(
            value, context,
        )
    }
}

unsafe impl<T, C> rkyv::bytecheck::CheckBytes<C> for ArchivedStackSafeVec<T>
where
    T: rkyv::Archive,
    rkyv::vec::ArchivedVec<T::Archived>: rkyv::bytecheck::CheckBytes<C>,
    C: Fallible + ?Sized,
{
    unsafe fn check_bytes(value: *const Self, context: &mut C) -> Result<(), C::Error> {
        check_archived_vec::<T, C>(value.cast(), context)
    }
}
