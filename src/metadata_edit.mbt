///|
/// Transaction-local metadata placement for an object rebuild. Released
/// metadata is available to the same rebuild before the free-space manager is
/// committed, so a replacement can reuse the storage it supersedes.
priv struct MetadataEdit {
  output : FixedArray[Byte]
  tail : @buffer.Buffer
  mut raw : RawSpaceState?
}

///|
fn Hdf5File::begin_metadata_edit(
  self : Hdf5File,
  release : Array[Hdf5FreeSection],
  output : FixedArray[Byte],
  tail : @buffer.Buffer,
) -> MetadataEdit raise Hdf5Error {
  let raw = match self.file_space_info() {
    Some(info) if supports_persisted_raw_space(info) =>
      Some(self.raw_space_state(info))
    _ => None
  }
  match raw {
    Some(state) => {
      self.validate_metadata_release(release, state)
      for region in release {
        state.release_metadata(region.address, region.size)
      }
      { output, tail, raw: Some(state), }
    }
    None => { output, tail, raw: None, }
  }
}

///|
fn MetadataEdit::reuse(
  self : MetadataEdit,
  size : UInt64,
  alignment : UInt64,
) -> UInt64? raise Hdf5Error {
  match self.raw {
    Some(state) => {
      let address = state.allocate_metadata(size, alignment)
      self.raw = Some(state)
      address
    }
    None => None
  }
}

///|
fn MetadataEdit::reuse_at(
  self : MetadataEdit,
  address : UInt64,
  size : UInt64,
) -> Bool raise Hdf5Error {
  match self.raw {
    Some(state) => {
      let reused = state.allocate_metadata_at(address, size)
      self.raw = Some(state)
      reused
    }
    None => false
  }
}

///|
fn MetadataEdit::reuse_preferred(
  self : MetadataEdit,
  preferred : Hdf5FreeSection?,
  size : UInt64,
  alignment : UInt64,
) -> UInt64? raise Hdf5Error {
  match preferred {
    Some(section) if size <= section.size =>
      if self.reuse_at(section.address, size) {
        return Some(section.address)
      }
    _ => ()
  }
  self.reuse(size, alignment)
}

///|
fn MetadataEdit::patch(
  self : MetadataEdit,
  file : Hdf5File,
  address : UInt64,
  payload : Bytes,
) -> Unit raise Hdf5Error {
  let offset = address_to_offset(address, file.superblock.base_address)
  patch_heap_output_bytes(self.output, offset, payload)
}

///|
fn MetadataEdit::append(
  self : MetadataEdit,
  file : Hdf5File,
  payload : Bytes,
  purpose : String,
) -> UInt64 raise Hdf5Error {
  append_aligned_bytes_to_tail(self.tail, file.bytes.length(), payload, purpose)
}

///|
fn plan_metadata_append(
  file : Hdf5File,
  tail_length : Int32,
  size : UInt64,
  purpose : String,
) -> (UInt64, Int32) raise Hdf5Error {
  guard size <= 0x7FFFFFFFUL else {
    raise UnsupportedFeature("metadata component is too large to " + purpose)
  }
  let file_length = file.bytes.length()
  let start = next_aligned_tail_start(file_length, tail_length, purpose)
  let consumed = start.reinterpret_as_int64() - Int64::from_int(file_length)
  guard consumed + size.reinterpret_as_int64() <= 0x7FFFFFFFL else {
    raise UnsupportedFeature("file is too large to " + purpose)
  }
  (
    file_offset_to_stored_address(start, file.superblock.base_address),
    (consumed + size.reinterpret_as_int64()).to_int(),
  )
}

///|
fn MetadataEdit::append_planned(
  self : MetadataEdit,
  file : Hdf5File,
  address : UInt64,
  payload : Bytes,
  purpose : String,
) -> Unit raise Hdf5Error {
  let start = append_aligned_bytes_to_tail(
    self.tail,
    file.bytes.length(),
    payload,
    purpose,
  )
  guard file_offset_to_stored_address(start, file.superblock.base_address) ==
    address else {
    raise InvalidField(
      "metadata component address changed while appending " + purpose,
    )
  }
}

///|
fn MetadataEdit::place(
  self : MetadataEdit,
  file : Hdf5File,
  payload : Bytes,
  purpose : String,
) -> UInt64 raise Hdf5Error {
  match self.reuse(payload.length().to_uint64(), 8UL) {
    Some(address) => {
      self.patch(file, address, payload)
      address
    }
    None => {
      let offset = self.append(file, payload, purpose)
      file_offset_to_stored_address(offset, file.superblock.base_address)
    }
  }
}

///|
fn Hdf5File::finish_metadata_edit(
  self : Hdf5File,
  edit : MetadataEdit,
) -> Bytes raise Hdf5Error {
  match edit.raw {
    Some(state) => self.commit_raw_space_state(state, edit.output, edit.tail)
    None => ()
  }
  self.finish_appended_image(edit.output, edit.tail)
}
