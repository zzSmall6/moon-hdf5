///|
priv struct ChunkSpacePatch {
  raw : RawSpaceState
  mut changed : Bool
}

///|
fn Hdf5File::chunk_space_patch(
  self : Hdf5File,
  header : ObjectHeader,
  metadata : DatasetMetadata,
) -> ChunkSpacePatch? raise Hdf5Error {
  if metadata.layout.chunk_index is Implicit {
    return None
  }
  let info = match self.file_space_info() {
    Some(info) if supports_persisted_raw_space(info) => info
    _ => return None
  }
  let raw = self.raw_space_state(info)
  let filters = match header.first(msg_filter_pipeline) {
    Some(message) => parse_filters(message, custom_filters=self.custom_filters)
    None => []
  }
  let absent = btree_v1_undefined_address(self.superblock.offset_size)
  let records = match metadata.layout.chunk_index {
    Single(_, _) =>
      if metadata.layout.data_address == absent {
        []
      } else {
        [
          single_chunk_slot_record(
            header,
            metadata,
            chunk_byte_size(
              metadata.layout.chunk_dimensions,
              metadata.datatype.size,
            ),
            self.superblock.length_size,
          ),
        ]
      }
    _ =>
      collect_raw_chunk_records(
        self.bytes,
        metadata.layout,
        metadata.dataspace,
        metadata.datatype,
        filters,
        self.superblock.offset_size,
        self.superblock.length_size,
        self.superblock.base_address,
      )
  }
  let live = records
    .filter(record => record.address != absent)
    .map(record => {
      address: record.address,
      size: record.size,
      section_type: 0,
    })
  space_validate_regions(live)
  for section in live {
    self.space_read(section.address, section.size.to_int()) |> ignore
    guard !raw.all_managers.any(item => {
      item.sections.any(free => {
        section.address < free.address + free.size &&
        free.address < section.address + section.size
      })
    }) else {
      raise InvalidField("live chunk storage overlaps recorded free space")
    }
  }
  Some({ raw, changed: false, })
}

///|
fn Hdf5File::allocate_patch_chunk(
  self : Hdf5File,
  space : ChunkSpacePatch?,
  output : FixedArray[Byte],
  tail : @buffer.Buffer,
  tail_base : Int32,
  payload : Bytes,
) -> UInt64 raise Hdf5Error {
  if space is Some(state) {
    if state.raw.allocate(payload.length().to_uint64(), 8UL) is Some(address) {
      state.changed = true
      let absolute = address_to_offset(address, self.superblock.base_address)
      output.blit_from_bytes(absolute, payload, 0, payload.length())
      return absolute.to_uint64()
    }
  }
  append_aligned_chunk_to_tail(tail, tail_base, payload)
}

///|
fn release_patch_chunk(
  space : ChunkSpacePatch?,
  address : UInt64,
  size : UInt64,
) -> Unit raise Hdf5Error {
  if space is Some(state) && size > 0UL {
    state.raw.release(address, size)
    state.changed = true
  }
}

///|
fn finish_chunk_space_patch(
  bytes : Bytes,
  space : ChunkSpacePatch?,
) -> Bytes raise Hdf5Error {
  let state = match space {
    Some(state) if state.changed => state
    _ => return bytes
  }
  let file = Hdf5File::parse(bytes)
  let output = bytes.to_fixedarray()
  let tail = @buffer.Buffer::Buffer()
  file.commit_raw_space_state(state.raw, output, tail)
  file.finish_appended_image(output, tail)
}
