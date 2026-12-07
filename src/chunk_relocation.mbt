///|
fn Hdf5File::relocate_chunk_storage(
  self : Hdf5File,
  header : ObjectHeader,
  metadata : DatasetMetadata,
  alignment : UInt64,
) -> Bytes raise Hdf5Error {
  guard header.first(msg_external_data_files) is None else {
    raise UnsupportedFeature("chunk relocation requires internal storage")
  }
  let info = match self.file_space_info() {
    Some(info) if supports_persisted_raw_space(info) => info
    _ =>
      raise UnsupportedFeature(
        "chunk relocation requires persistent aggregate free space",
      )
  }
  let state = self.raw_space_state(info)
  let filters = match header.first(msg_filter_pipeline) {
    Some(message) => parse_filters(message, custom_filters=self.custom_filters)
    None => []
  }
  let records = match metadata.layout.chunk_index {
    Implicit =>
      if header.first(msg_filter_pipeline) is Some(_) ||
        metadata.layout.data_address ==
        btree_v1_undefined_address(self.superblock.offset_size) {
        []
      } else {
        let size = match
          implicit_chunk_storage_size(
            metadata.layout,
            metadata.dataspace,
            metadata.datatype,
          ) {
          Some(size) if size > 0UL => size
          _ =>
            raise InvalidField(
              "implicit chunk index does not expose a dense storage extent",
            )
        }
        let message = match header.first(msg_data_layout) {
          Some(message) => message
          None =>
            raise InvalidField(
              "dataset is missing a required object header message",
            )
        }
        let record = implicit_chunk_slot_record(
          metadata.layout.data_address,
          size,
        )
        [
          {
            ..record,
            address_offset: metadata.layout.data_address_offset,
            address_width: metadata.layout.data_address_width,
            metadata_start: message.chunk_start,
            metadata_checksum_offset: message.checksum_offset,
          },
        ]
      }
    Single(_, _) => {
      let absent = btree_v1_undefined_address(self.superblock.offset_size)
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
  let absent = btree_v1_undefined_address(self.superblock.offset_size)
  let allocated = records.filter(record => record.address != absent)
  if allocated.is_empty() {
    return self.bytes
  }
  let live = allocated.map(record => {
    address: record.address,
    size: record.size,
    section_type: 0,
  })
  space_validate_regions(live)
  for record in allocated {
    guard record.address_offset >= 0 &&
      record.address_width > 0 &&
      record.size > 0UL &&
      record.size <= 0x7FFFFFFFUL else {
      raise UnsupportedFeature(
        "chunk index does not expose a writable allocated record",
      )
    }
    self.space_read(record.address, record.size.to_int()) |> ignore
    guard !state.all_managers.any(item => {
      item.sections.any(section => {
        section.address < record.address + record.size &&
        record.address < section.address + section.size
      })
    }) else {
      raise InvalidField("live chunk storage overlaps recorded free space")
    }
  }
  let output = self.bytes.to_fixedarray()
  let tail = @buffer.Buffer::Buffer()
  let destinations : Array[UInt64] = []
  let appended : Array[Bool] = []
  for record in allocated {
    match state.allocate(record.size, alignment) {
      Some(address) => {
        destinations.push(address)
        appended.push(false)
      }
      None =>
        if state.has_backing_space() {
          raise UnsupportedFeature(
            "insufficient persisted free space to relocate all chunks",
          )
        } else {
          let payload = self.space_read(record.address, record.size.to_int())
          let offset = append_aligned_bytes_to_tail_with_alignment(
            tail,
            self.bytes.length(),
            payload,
            alignment,
            "relocate a chunk",
          )
          destinations.push(
            file_offset_to_stored_address(offset, self.superblock.base_address),
          )
          appended.push(true)
        }
    }
  }
  for section in live {
    state.release(section.address, section.size)
  }
  self.commit_raw_space_state(state, output, tail)
  let checksums : Array[(Int32, Int32)] = []
  for index in 0..<allocated.length() {
    let record = allocated[index]
    if !appended[index] {
      let payload = self.space_read(record.address, record.size.to_int())
      let destination = address_to_offset(
        destinations[index],
        self.superblock.base_address,
      )
      output.blit_from_bytes(destination, payload, 0, payload.length())
    }
    patch_chunk_address_field(output, record, destinations[index])
    if record.metadata_start >= 0 && record.metadata_checksum_offset >= 0 {
      let region = (record.metadata_start, record.metadata_checksum_offset)
      if !checksums.contains(region) {
        checksums.push(region)
      }
    }
  }
  for (start, checksum) in checksums {
    patch_metadata_checksum_in_place(output, start, checksum)
  }
  self.finish_appended_image(output, tail)
}
