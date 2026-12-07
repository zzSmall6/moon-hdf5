///|
fn Hdf5File::clear_shrunk_array_records(
  self : Hdf5File,
  metadata : DatasetMetadata,
  records : Array[RawChunkRecord],
  dimensions : Array[UInt64],
) -> Bytes raise Hdf5Error {
  let info = read_extensible_array_header_info(
    self.bytes,
    metadata.layout,
    self.superblock.offset_size,
    self.superblock.length_size,
    self.superblock.base_address,
  )
  let (order, grid, _) = extensible_array_geometry(
    metadata.layout,
    metadata.dataspace,
    self.superblock.length_size,
    info.maximum_set,
  )
  let output = self.bytes.to_fixedarray()
  let absent = btree_v1_undefined_address(self.superblock.offset_size)
  let checksums : Array[(Int32, Int32)] = []
  let mut maximum_set = 0UL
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
      guard record.metadata_start >= 0 && record.metadata_checksum_offset >= 0 else {
        raise InvalidField("extensible-array slot lacks checksum location")
      }
      patch_chunk_address_field(output, record, absent)
      if record.stored_size_offset >= 0 {
        patch_stored_size_field(output, record, 0UL)
      }
      if record.mask_offset >= 0 {
        patch_chunk_mask_field(output, record, 0U)
      }
      let region = (record.metadata_start, record.metadata_checksum_offset)
      if !checksums.contains(region) {
        checksums.push(region)
      }
    } else {
      let mut slot = 0UL
      for axis in order {
        slot = slot * grid[axis].reinterpret_as_uint64() +
          record.offsets[axis] /
          metadata.layout.chunk_dimensions[axis].to_uint64()
      }
      if slot + 1UL > maximum_set {
        maximum_set = slot + 1UL
      }
    }
  }
  for (start, checksum) in checksums {
    patch_metadata_checksum_in_place(output, start, checksum)
  }
  patch_little_endian_uint(
    output,
    info.maximum_set_offset,
    self.superblock.length_size,
    maximum_set,
    "shrunk extensible-array maximum index",
  )
  patch_metadata_checksum_in_place(
    output,
    address_to_offset(
      metadata.layout.data_address,
      self.superblock.base_address,
    ),
    info.header_checksum_offset,
  )
  output.unsafe_reinterpret_as_bytes()
}

///|
fn Hdf5File::clear_shrunk_fixed_array_records(
  self : Hdf5File,
  records : Array[RawChunkRecord],
  dimensions : Array[UInt64],
) -> Bytes raise Hdf5Error {
  let output = self.bytes.to_fixedarray()
  let absent = btree_v1_undefined_address(self.superblock.offset_size)
  let checksums : Array[(Int32, Int32)] = []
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
    if !outside {
      continue
    }
    guard record.metadata_start >= 0 && record.metadata_checksum_offset >= 0 else {
      raise InvalidField("fixed-array slot lacks checksum location")
    }
    patch_chunk_address_field(output, record, absent)
    if record.stored_size_offset >= 0 {
      patch_stored_size_field(output, record, 0UL)
    }
    if record.mask_offset >= 0 {
      patch_chunk_mask_field(output, record, 0U)
    }
    let region = (record.metadata_start, record.metadata_checksum_offset)
    if !checksums.contains(region) {
      checksums.push(region)
    }
  }
  for (start, checksum) in checksums {
    patch_metadata_checksum_in_place(output, start, checksum)
  }
  output.unsafe_reinterpret_as_bytes()
}

///|
fn Hdf5File::clear_shrunk_single_chunk_records(
  self : Hdf5File,
  header : ObjectHeader,
  metadata : DatasetMetadata,
) -> Bytes raise Hdf5Error {
  let output = self.bytes.to_fixedarray()
  let absent = btree_v1_undefined_address(self.superblock.offset_size)
  let record = single_chunk_slot_record(
    header,
    metadata,
    chunk_byte_size(metadata.layout.chunk_dimensions, metadata.datatype.size),
    self.superblock.length_size,
  )
  if record.address == absent {
    return self.bytes
  }
  patch_chunk_address_field(output, record, absent)
  if record.stored_size_offset >= 0 {
    patch_stored_size_field(output, record, 0UL)
  }
  if record.mask_offset >= 0 {
    patch_chunk_mask_field(output, record, 0U)
  }
  if record.metadata_start >= 0 && record.metadata_checksum_offset >= 0 {
    patch_metadata_checksum_in_place(
      output,
      record.metadata_start,
      record.metadata_checksum_offset,
    )
  }
  output.unsafe_reinterpret_as_bytes()
}
