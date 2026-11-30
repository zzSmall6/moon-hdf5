///|
fn Hdf5File::prepare_shrunk_storage(
  self : Hdf5File,
  node : Hdf5Node,
  header : ObjectHeader,
  metadata : DatasetMetadata,
  dimensions : Array[UInt64],
) -> (Bytes, ChunkSpacePatch?) raise Hdf5Error {
  guard metadata.layout.chunk_index is BTreeV1 ||
    metadata.layout.chunk_index is BTreeV2(_) ||
    metadata.layout.chunk_index is ExtensibleArray(_) else {
    return (self.bytes, None)
  }
  let mut shrinking = false
  for axis in 0..<dimensions.length() {
    if dimensions[axis] > metadata.dataspace.dimensions[axis] {
      return (self.bytes, None)
    }
    if dimensions[axis] < metadata.dataspace.dimensions[axis] {
      if dimensions[axis] % metadata.layout.chunk_dimensions[axis].to_uint64() !=
        0UL {
        return (self.bytes, None)
      }
      shrinking = true
    }
  }
  if !shrinking {
    return (self.bytes, None)
  }
  let state = match self.prepare_deleted_storage(node) {
    Some(state) => state
    None => return (self.bytes, None)
  }
  let filters = match header.first(msg_filter_pipeline) {
    Some(message) => parse_filters(message, custom_filters=self.custom_filters)
    None => []
  }
  let records = collect_raw_chunk_records(
    self.bytes,
    metadata.layout,
    metadata.dataspace,
    metadata.datatype,
    filters,
    self.superblock.offset_size,
    self.superblock.length_size,
    self.superblock.base_address,
  )
  let kept : Array[RawChunkRecord] = []
  state.released.clear()
  let absent = btree_v1_undefined_address(self.superblock.offset_size)
  for record in records {
    if record.address == absent {
      continue
    }
    let mut outside = false
    for axis in 0..<dimensions.length() {
      if record.offsets[axis] >= dimensions[axis] {
        outside = true
      }
    }
    if outside {
      state.released.push({
        address: record.address,
        size: record.size,
        section_type: 0,
      })
    } else {
      kept.push(record)
    }
  }
  if state.released.is_empty() {
    return (self.bytes, None)
  }
  if metadata.layout.chunk_index is ExtensibleArray(_) {
    return (
      self.clear_shrunk_array_records(metadata, records, dimensions),
      Some(state),
    )
  }
  let tail = @buffer.Buffer::Buffer()
  let offset = next_aligned_tail_start(
    self.bytes.length(),
    0,
    "rebuild shrunk chunk index",
  )
  let address = file_offset_to_stored_address(
    offset,
    self.superblock.base_address,
  )
  let tree = match metadata.layout.chunk_index {
    BTreeV1 if kept.is_empty() => {
      let buffer = @buffer.Buffer::Buffer()
      buffer.write_bytes(b"TREE\x01\x00")
      buffer.write_uint16_le(0)
      let absent = btree_v1_undefined_address(self.superblock.offset_size)
      write_uint_width(buffer, absent, self.superblock.offset_size)
      write_uint_width(buffer, absent, self.superblock.offset_size)
      let size = btree_v1_node_size(
        dimensions.length(),
        self.superblock.offset_size,
        self.btree_v1_k() * 2,
      )
      writer_write_zeros(buffer, size - buffer.length())
      buffer.to_bytes()
    }
    BTreeV1 =>
      encode_btree_v1_chunk_tree(
        address,
        kept.map(record => {
          address: record.address,
          size: record.size,
          mask: record.mask,
          offsets: record.offsets,
        }),
        metadata.layout.chunk_dimensions.map(width => width.to_int64()),
        metadata.datatype.size,
        self.superblock.offset_size,
        self.btree_v1_k() * 2,
      )
    BTreeV2(config) => {
      let filtered = filters.length() > 0
      let original_header = address_to_offset(
        metadata.layout.data_address,
        self.superblock.base_address,
      )
      let original_record_size = read_uint_at(
        self.bytes,
        original_header + 10,
        2,
        true,
      ).to_int()
      let size_width = if filtered {
        original_record_size -
        self.superblock.offset_size -
        4 -
        8 * dimensions.length()
      } else {
        0
      }
      let encoded = kept.map(record => {
        let coordinates = Array::make(dimensions.length(), 0UL)
        for axis in 0..<dimensions.length() {
          coordinates[axis] = record.offsets[axis] /
            metadata.layout.chunk_dimensions[axis].to_uint64()
        }
        encode_btree_v2_chunk_record(
          record.address,
          record.size,
          record.mask,
          coordinates,
          filtered,
          size_width,
          self.superblock.offset_size,
        )
      })
      encode_btree_v2_chunk_tree(
        address,
        encoded,
        config,
        self.superblock.offset_size,
        self.superblock.length_size,
        self.superblock.offset_size +
        (if filtered { size_width + 4 } else { 0 }) +
        8 * dimensions.length(),
        if filtered {
          11
        } else {
          10
        },
      )
    }
    _ => raise InvalidField("unexpected shrink index")
  }
  append_aligned_bytes_to_tail(
    tail,
    self.bytes.length(),
    tree,
    "rebuild shrunk chunk index",
  )
  |> ignore
  let output = self.bytes.to_fixedarray()
  patch_little_endian_uint(
    output,
    metadata.layout.data_address_offset,
    metadata.layout.data_address_width,
    address,
    "shrunk chunk index address",
  )
  let message = header.first(msg_data_layout).unwrap()
  if message.checksum_offset >= 0 {
    patch_metadata_checksum_in_place(
      output,
      message.chunk_start,
      message.checksum_offset,
    )
  }
  (self.finish_appended_image(output, tail), Some(state))
}
