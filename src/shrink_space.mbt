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
    metadata.layout.chunk_index is ExtensibleArray(_) ||
    metadata.layout.chunk_index is FixedArray(_) ||
    metadata.layout.chunk_index is Single(_, _) else {
    return (self.bytes, None)
  }
  let mut shrinking = false
  for axis in 0..<dimensions.length() {
    if dimensions[axis] < metadata.dataspace.dimensions[axis] {
      shrinking = true
    }
  }
  if !shrinking {
    return (self.bytes, None)
  }
  let state = self.prepare_deleted_storage(node, allow_empty=true)
  let reclaim = state is Some(_)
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
  let removed : Array[Hdf5FreeSection] = []
  if state is Some(state) {
    state.raw.reset()
    state.changed = false
  }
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
      removed.push({
        address: record.address,
        size: record.size,
        section_type: 0,
      })
    } else {
      kept.push(record)
    }
  }
  let mut prepared = self.bytes
  let mut metadata_releases : Array[Hdf5FreeSection] = []
  if metadata.layout.chunk_index is ExtensibleArray(_) {
    let (bytes, releases) = self.clear_shrunk_array_records(
      metadata, records, dimensions, reclaim,
    )
    prepared = bytes
    metadata_releases = releases
  } else if metadata.layout.chunk_index is FixedArray(_) {
    let (bytes, releases) = self.clear_shrunk_fixed_array_records(
      metadata, records, dimensions, reclaim,
    )
    prepared = bytes
    metadata_releases = releases
  } else if removed.is_empty() {
    return (self.bytes, None)
  } else if metadata.layout.chunk_index is Single(_, _) {
    prepared = self.clear_shrunk_single_chunk_records(header, metadata)
  } else {
    prepared = self.rebuild_existing_chunk_tree(
      header,
      metadata,
      kept,
      self.bytes.to_fixedarray(),
      @buffer.Buffer::Buffer(),
    )
  }
  if state is Some(state) {
    if !removed.is_empty() || !metadata_releases.is_empty() {
      state.changed = false
      state.deferred = true
      state.raw_releases = removed
      state.metadata_releases = metadata_releases
      return (prepared, Some(state))
    }
    return (prepared, None)
  }
  (prepared, None)
}

///|
fn Hdf5File::encode_shrunk_chunk_tree(
  self : Hdf5File,
  header : ObjectHeader,
  metadata : DatasetMetadata,
  kept : Array[RawChunkRecord],
  address : UInt64,
) -> Bytes raise Hdf5Error {
  let filters = match header.first(msg_filter_pipeline) {
    Some(message) => parse_filters(message, custom_filters=self.custom_filters)
    None => []
  }
  match metadata.layout.chunk_index {
    BTreeV1 if kept.is_empty() => {
      let buffer = @buffer.Buffer::Buffer()
      buffer.write_bytes(b"TREE\x01\x00")
      buffer.write_uint16_le(0)
      let absent = btree_v1_undefined_address(self.superblock.offset_size)
      write_uint_width(buffer, absent, self.superblock.offset_size)
      write_uint_width(buffer, absent, self.superblock.offset_size)
      let size = btree_v1_node_size(
        metadata.dataspace.dimensions.length(),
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
      let mut size_width = if filtered {
        original_record_size -
        self.superblock.offset_size -
        4 -
        8 * metadata.dataspace.dimensions.length()
      } else {
        0
      }
      if filtered {
        for record in kept {
          size_width = size_width.max(btree_integer_width(record.size))
        }
      }
      let encoded = kept.map(record => {
        let coordinates = Array::make(
          metadata.dataspace.dimensions.length(),
          0UL,
        )
        for axis in 0..<metadata.dataspace.dimensions.length() {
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
        8 * metadata.dataspace.dimensions.length(),
        if filtered {
          11
        } else {
          10
        },
      )
    }
    _ => raise InvalidField("unexpected shrink index")
  }
}

///|
fn Hdf5File::rebuild_existing_chunk_tree(
  self : Hdf5File,
  header : ObjectHeader,
  metadata : DatasetMetadata,
  kept : Array[RawChunkRecord],
  output : FixedArray[Byte],
  tail : @buffer.Buffer,
) -> Bytes raise Hdf5Error {
  let old_sections = self.chunk_index_storage_sections(metadata)
  let edit = self.begin_metadata_edit(old_sections, output, tail)
  let provisional = self.encode_shrunk_chunk_tree(
    header,
    metadata,
    kept,
    metadata.layout.data_address,
  )
  let size = provisional.length().to_uint64()
  let preferred = self.metadata_component_span(old_sections)
  let reused = edit.reuse_preferred(preferred, size, 8UL)
  let (address, tree) = match reused {
    Some(address) => {
      let encoded = if address == metadata.layout.data_address {
        provisional
      } else {
        self.encode_shrunk_chunk_tree(header, metadata, kept, address)
      }
      guard encoded.length() == provisional.length() else {
        raise InvalidField("shrunk chunk index size changed after placement")
      }
      (address, encoded)
    }
    None => {
      let (address, _next) = plan_metadata_append(
        self,
        tail.length(),
        size,
        "rebuild shrunk chunk index",
      )
      let encoded = self.encode_shrunk_chunk_tree(
        header, metadata, kept, address,
      )
      guard encoded.length() == provisional.length() else {
        raise InvalidField("shrunk chunk index size changed while appending")
      }
      (address, encoded)
    }
  }
  match reused {
    Some(_) => edit.patch(self, address, tree)
    None =>
      edit.append_planned(self, address, tree, "rebuild shrunk chunk index")
  }
  patch_little_endian_uint(
    edit.output,
    metadata.layout.data_address_offset,
    metadata.layout.data_address_width,
    address,
    "shrunk chunk index address",
  )
  let message = header.first(msg_data_layout).unwrap()
  if message.checksum_offset >= 0 {
    patch_metadata_checksum_in_place(
      edit.output,
      message.chunk_start,
      message.checksum_offset,
    )
  }
  self.finish_metadata_edit(edit)
}
