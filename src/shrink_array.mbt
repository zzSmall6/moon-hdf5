///|
fn shrink_record_inside(
  offsets : Array[UInt64],
  dimensions : Array[UInt64],
) -> Bool {
  for axis in 0..<dimensions.length() {
    if offsets[axis] >= dimensions[axis] {
      return false
    }
  }
  true
}

///|
fn clear_shrink_chunk_slot(
  output : FixedArray[Byte],
  record : RawChunkRecord,
  absent : UInt64,
) -> Unit raise Hdf5Error {
  patch_chunk_address_field(output, record, absent)
  if record.stored_size_offset >= 0 {
    patch_stored_size_field(output, record, 0UL)
  }
  if record.mask_offset >= 0 {
    patch_chunk_mask_field(output, record, 0U)
  }
}

///|
priv struct FixedArrayShrinkHeader {
  header_offset : Int32
  block_address : UInt64
  block_address_offset : Int32
  header_checksum_offset : Int32
  maximum : UInt64
  entry_size : Int32
  page_bits : Int32
}

///|
fn Hdf5File::read_shrink_fixed_array_header(
  self : Hdf5File,
  layout : DataLayout,
) -> FixedArrayShrinkHeader raise Hdf5Error {
  let offset_size = self.superblock.offset_size
  let length_size = self.superblock.length_size
  let header_offset = address_to_offset(
    layout.data_address,
    self.superblock.base_address,
  )
  let header_content = 8 + length_size + offset_size
  let header = Reader::at(self.bytes, header_offset)
  guard header.read_bytes(4) == b"FAHD" && header.read_u8() == b'\x00' else {
    raise InvalidField("invalid fixed array header")
  }
  header.read_u8() |> ignore
  let entry_size = header.read_u8().to_int()
  let page_bits = header.read_u8().to_int()
  guard page_bits > 0 && page_bits <= 31 && entry_size > 0 else {
    raise InvalidField("invalid fixed array header fields")
  }
  let maximum = header.read_uint_le(length_size)
  guard maximum <= 0x7FFFFFFFUL else {
    raise InvalidField("fixed array entry count is too large")
  }
  let block_address_offset = header.position()
  let block_address = header.read_uint_le(offset_size)
  let header_checksum_offset = header.position()
  guard header_checksum_offset == header_offset + header_content else {
    raise InvalidField("fixed array header size mismatch")
  }
  verify_metadata_checksum(
    self.bytes,
    header_offset,
    header_checksum_offset,
    "fixed array header",
  )
  {
    header_offset,
    block_address,
    block_address_offset,
    header_checksum_offset,
    maximum,
    entry_size,
    page_bits,
  }
}

///|
fn fixed_array_shrink_data_block_size(
  maximum : UInt64,
  entry_size : Int32,
  page_bits : Int32,
  offset_size : Int32,
) -> UInt64 raise Hdf5Error {
  guard page_bits > 0 && page_bits <= 31 && entry_size > 0 else {
    raise InvalidField("invalid fixed array header fields")
  }
  let page_entries = 1UL << page_bits
  let paged = maximum > page_entries
  let page_count = (maximum + page_entries - 1UL) / page_entries
  let bitmap_size = if paged { ((page_count + 7UL) / 8UL).to_int() } else { 0 }
  let entries_storage = maximum * entry_size.to_uint64() +
    (if paged { page_count } else { 1UL }) * 4UL
  let block_size = (6 + offset_size).to_uint64() +
    (if paged { bitmap_size.to_uint64() + 4UL } else { 0UL }) +
    entries_storage
  guard block_size > 0UL && block_size <= 0x7FFFFFFFUL else {
    raise InvalidField("fixed array data block size is out of range")
  }
  block_size
}

///|
fn Hdf5File::clear_shrunk_fixed_array_records(
  self : Hdf5File,
  metadata : DatasetMetadata,
  records : Array[RawChunkRecord],
  dimensions : Array[UInt64],
  reclaim : Bool,
) -> (Bytes, Array[Hdf5FreeSection]) raise Hdf5Error {
  let output = self.bytes.to_fixedarray()
  let releases : Array[Hdf5FreeSection] = []
  let absent = btree_v1_undefined_address(self.superblock.offset_size)
  let header = self.read_shrink_fixed_array_header(metadata.layout)
  if header.block_address == absent {
    return (self.bytes, releases)
  }
  let mut has_retained = false
  let mut outside_count = 0
  for record in records {
    if record.address == absent {
      continue
    }
    if shrink_record_inside(record.offsets, dimensions) {
      has_retained = true
    } else {
      outside_count = outside_count + 1
    }
  }
  if reclaim && !has_retained {
    patch_little_endian_uint(
      output,
      header.block_address_offset,
      self.superblock.offset_size,
      absent,
      "fixed array data block address",
    )
    patch_metadata_checksum_in_place(
      output,
      header.header_offset,
      header.header_checksum_offset,
    )
    let block_size = fixed_array_shrink_data_block_size(
      header.maximum,
      header.entry_size,
      header.page_bits,
      self.superblock.offset_size,
    )
    metadata_add_region(releases, header.block_address, block_size)
    return (output.unsafe_reinterpret_as_bytes(), releases)
  }
  if outside_count == 0 {
    return (self.bytes, releases)
  }
  let checksums : Array[(Int32, Int32)] = []
  for record in records {
    if record.address == absent ||
      shrink_record_inside(record.offsets, dimensions) {
      continue
    }
    guard record.metadata_start >= 0 && record.metadata_checksum_offset >= 0 else {
      raise InvalidField("fixed-array slot lacks checksum location")
    }
    clear_shrink_chunk_slot(output, record, absent)
    let region = (record.metadata_start, record.metadata_checksum_offset)
    if !checksums.contains(region) {
      checksums.push(region)
    }
  }
  for (start, checksum) in checksums {
    patch_metadata_checksum_in_place(output, start, checksum)
  }
  (output.unsafe_reinterpret_as_bytes(), releases)
}

///|
priv struct ShrinkExtensibleBlock {
  address : UInt64
  extent : UInt64
  slot_start : Int64
  count : Int64
  pointer_offset : Int32
  super_index : Int32
  super_block_index : Int32
  bitmap_offset : Int32
  bitmap_size : Int32
  bitmap_pages : Int64
}

///|
priv struct ShrinkExtensibleSuper {
  address : UInt64
  extent : UInt64
  content_start : Int32
  checksum_offset : Int32
  pointer_offset : Int32
}

///|
priv struct ShrinkExtensibleStructure {
  index_offset : Int32
  index_checksum_offset : Int32
  index_extent : UInt64
  blocks : Array[ShrinkExtensibleBlock]
  supers : Array[ShrinkExtensibleSuper]
}

///|
priv struct ShrinkExtensibleOutsideRecord {
  record : RawChunkRecord
  block_index : Int32
}

///|
fn Hdf5File::verify_shrink_extensible_data_block(
  self : Hdf5File,
  address : UInt64,
  layout : DataLayout,
  info : ExtensibleArrayHeaderInfo,
  block_offset : Int64,
  extent : Int64,
  offset_size : Int32,
  block_offset_width : Int32,
) -> Unit raise Hdf5Error {
  guard extent > 0L && extent <= 0x7FFFFFFFL else {
    raise InvalidField("extensible array data block size is out of range")
  }
  let file_offset = address_to_offset(address, self.superblock.base_address)
  guard file_offset.to_int64() + extent <= self.bytes.length().to_int64() else {
    raise InvalidField("extensible array data block extends beyond input")
  }
  let block = Reader::at(self.bytes, file_offset)
  guard block.read_bytes(4) == b"EADB" &&
    block.read_u8() == b'\x00' &&
    block.read_u8().to_int() == info.client &&
    block.read_uint_le(offset_size) == layout.data_address else {
    raise InvalidField("invalid extensible array data block")
  }
  guard block.read_var_uint_le(block_offset_width) ==
    block_offset.reinterpret_as_uint64() else {
    raise InvalidField("invalid extensible array data block offset")
  }
}

///|
fn Hdf5File::read_shrink_extensible_structure(
  self : Hdf5File,
  metadata : DatasetMetadata,
  info : ExtensibleArrayHeaderInfo,
  traverse_limit : Int64,
) -> ShrinkExtensibleStructure raise Hdf5Error {
  let layout = metadata.layout
  let offset_size = self.superblock.offset_size
  let base_address = self.superblock.base_address
  let undefined = heap_undefined_address(offset_size)
  let config = info.config
  let first_super = 2 * array_log2(config.min_pointers)
  let levels = 1 + config.max_bits - array_log2(config.min_elements)
  let direct_count = 2 * (config.min_pointers - 1)
  let index_content64 = 6L +
    offset_size.to_int64() +
    config.index_elements.to_int64() * info.entry_size.to_int64() +
    (direct_count + levels - first_super).to_int64() * offset_size.to_int64()
  guard levels >= first_super &&
    direct_count >= 0 &&
    index_content64 > 0L &&
    index_content64 <= 0x7FFFFFFFL else {
    raise InvalidField("extensible array index block size is out of range")
  }
  let index_content = index_content64.to_int()
  let index_offset = address_to_offset(info.index_address, base_address)
  verify_metadata_checksum(
    self.bytes,
    index_offset,
    index_offset + index_content,
    "extensible array index block",
  )
  let index = Reader::at(self.bytes, index_offset)
  guard index.read_bytes(4) == b"EAIB" &&
    index.read_u8() == b'\x00' &&
    index.read_u8().to_int() == info.client &&
    index.read_uint_le(offset_size) == layout.data_address else {
    raise InvalidField("invalid extensible array index block")
  }
  let entry_start = index.position()
  let direct_start = entry_start + config.index_elements * info.entry_size
  let super_start = direct_start + direct_count * offset_size
  let block_offset_width = (config.max_bits + 7) / 8
  let blocks : Array[ShrinkExtensibleBlock] = []
  let supers : Array[ShrinkExtensibleSuper] = []
  let mut start = 0L
  let mut direct_pointer_index = 0
  for level in 0..<levels {
    if config.index_elements.to_int64() + start >= traverse_limit {
      break
    }
    let blocks_in_level = 1L << (level / 2)
    let count = config.min_elements.to_int64() << ((level + 1) / 2)
    guard blocks_in_level > 0L && count > 0L && blocks_in_level <= 0x7FFFFFFFL else {
      raise InvalidField("extensible array level geometry is out of range")
    }
    if level < first_super {
      for block_index in 0..<blocks_in_level.to_int() {
        let pointer_index = direct_pointer_index + block_index
        let pointer_offset = direct_start + pointer_index * offset_size
        let address = read_uint_at(
          self.bytes,
          pointer_offset,
          offset_size,
          true,
        )
        let block_offset = start + pointer_index.to_int64() * count
        if address != undefined {
          let extent = extensible_data_block_size(
            config,
            count,
            offset_size,
            info.entry_size,
          )
          self.verify_shrink_extensible_data_block(
            address, layout, info, block_offset, extent, offset_size, block_offset_width,
          )
          blocks.push({
            address,
            extent: extent.reinterpret_as_uint64(),
            slot_start: config.index_elements.to_int64() +
            start +
            block_index.to_int64() * count,
            count,
            pointer_offset,
            super_index: -1,
            super_block_index: -1,
            bitmap_offset: -1,
            bitmap_size: 0,
            bitmap_pages: 0L,
          })
        }
      }
      direct_pointer_index = direct_pointer_index + blocks_in_level.to_int()
      start = start + blocks_in_level * count
    } else {
      let page_size = 1L << config.page_bits
      let pages = if count > page_size { count / page_size } else { 0L }
      let bitmap_bytes_per_block = ((pages + 7L) / 8L).to_int()
      let bitmap_size = blocks_in_level * bitmap_bytes_per_block.to_int64()
      let super_content64 = 6L +
        offset_size.to_int64() +
        block_offset_width.to_int64() +
        bitmap_size +
        blocks_in_level * offset_size.to_int64()
      guard super_content64 > 0L && super_content64 <= 0x7FFFFFFFL else {
        raise InvalidField("extensible array super block is too large")
      }
      let super_content = super_content64.to_int()
      let super_pointer_offset = super_start +
        (level - first_super) * offset_size
      let super_address = read_uint_at(
        self.bytes,
        super_pointer_offset,
        offset_size,
        true,
      )
      if super_address != undefined {
        let super_offset = address_to_offset(super_address, base_address)
        guard super_offset.to_int64() + super_content64 + 4L <=
          self.bytes.length().to_int64() else {
          raise InvalidField(
            "extensible array super block extends beyond input",
          )
        }
        verify_metadata_checksum(
          self.bytes,
          super_offset,
          super_offset + super_content,
          "extensible array super block",
        )
        let super_reader = Reader::at(self.bytes, super_offset)
        guard super_reader.read_bytes(4) == b"EASB" &&
          super_reader.read_u8() == b'\x00' &&
          super_reader.read_u8().to_int() == info.client &&
          super_reader.read_uint_le(offset_size) == layout.data_address else {
          raise InvalidField("invalid extensible array super block")
        }
        guard super_reader.read_var_uint_le(block_offset_width) ==
          start.reinterpret_as_uint64() else {
          raise InvalidField("invalid extensible array super block offset")
        }
        let bitmap_offset = super_offset + 6 + offset_size + block_offset_width
        let child_pointer_start = bitmap_offset + bitmap_size.to_int()
        let super_index = supers.length()
        supers.push({
          address: super_address,
          extent: (super_content64 + 4L).reinterpret_as_uint64(),
          content_start: super_offset,
          checksum_offset: super_offset + super_content,
          pointer_offset: super_pointer_offset,
        })
        for block_index in 0..<blocks_in_level.to_int() {
          let pointer_offset = child_pointer_start + block_index * offset_size
          let address = read_uint_at(
            self.bytes,
            pointer_offset,
            offset_size,
            true,
          )
          let block_offset = start + block_index.to_int64() * count
          if address != undefined {
            let extent = extensible_data_block_size(
              config,
              count,
              offset_size,
              info.entry_size,
            )
            self.verify_shrink_extensible_data_block(
              address, layout, info, block_offset, extent, offset_size, block_offset_width,
            )
            blocks.push({
              address,
              extent: extent.reinterpret_as_uint64(),
              slot_start: config.index_elements.to_int64() +
              start +
              block_index.to_int64() * count,
              count,
              pointer_offset,
              super_index,
              super_block_index: block_index,
              bitmap_offset,
              bitmap_size: bitmap_size.to_int(),
              bitmap_pages: pages,
            })
          }
        }
      }
      start = start + blocks_in_level * count
    }
  }
  {
    index_offset,
    index_checksum_offset: index_offset + index_content,
    index_extent: (index_content64 + 4L).reinterpret_as_uint64(),
    blocks,
    supers,
  }
}

///|
fn find_shrink_extensible_block(
  blocks : Array[ShrinkExtensibleBlock],
  slot : UInt64,
) -> Int32 {
  let mut low = 0
  let mut high = blocks.length()
  while low < high {
    let middle = (low + high) / 2
    let block = blocks[middle]
    let start = block.slot_start.reinterpret_as_uint64()
    let end = start + block.count.reinterpret_as_uint64()
    if slot < start {
      high = middle
    } else if slot >= end {
      low = middle + 1
    } else {
      return middle
    }
  }
  -1
}

///|
fn shrink_saturating_sub(left : UInt64, right : UInt64) -> UInt64 {
  if left > right {
    left - right
  } else {
    0UL
  }
}

///|
fn Hdf5File::clear_shrunk_array_records(
  self : Hdf5File,
  metadata : DatasetMetadata,
  records : Array[RawChunkRecord],
  dimensions : Array[UInt64],
  reclaim : Bool,
) -> (Bytes, Array[Hdf5FreeSection]) raise Hdf5Error {
  let offset_size = self.superblock.offset_size
  let length_size = self.superblock.length_size
  let absent = btree_v1_undefined_address(offset_size)
  let info = read_extensible_array_header_info(
    self.bytes,
    metadata.layout,
    offset_size,
    length_size,
    self.superblock.base_address,
  )
  let releases : Array[Hdf5FreeSection] = []
  let (order, grid, limit) = extensible_array_geometry(
    metadata.layout,
    metadata.dataspace,
    length_size,
    info.maximum_set,
  )
  let total = product(grid).reinterpret_as_uint64()
  let output = self.bytes.to_fixedarray()
  if info.index_address == absent || (!reclaim && limit <= 0L) {
    return (self.bytes, releases)
  }
  let traverse_limit = if reclaim {
    total.reinterpret_as_int64()
  } else {
    limit
  }
  let structure = self.read_shrink_extensible_structure(
    metadata, info, traverse_limit,
  )
  let blocks = structure.blocks
  let supers = structure.supers
  let retained_blocks = Array::make(blocks.length(), false)
  let mut index_retained = false
  let mut maximum_set = 0UL
  let outside_records : Array[ShrinkExtensibleOutsideRecord] = []
  for record in records {
    if record.address == absent {
      continue
    }
    let mut slot = 0UL
    for axis in order {
      slot = slot * grid[axis].reinterpret_as_uint64() +
        record.offsets[axis] /
        metadata.layout.chunk_dimensions[axis].to_uint64()
    }
    if shrink_record_inside(record.offsets, dimensions) {
      if slot + 1UL > maximum_set {
        maximum_set = slot + 1UL
      }
      if slot < info.config.index_elements.to_uint64() {
        index_retained = true
      } else {
        let block_index = find_shrink_extensible_block(blocks, slot)
        guard block_index >= 0 else {
          raise InvalidField("extensible array record has no owning data block")
        }
        retained_blocks[block_index] = true
      }
    } else if slot < info.config.index_elements.to_uint64() {
      outside_records.push({ record, block_index: -1, })
    } else {
      let block_index = find_shrink_extensible_block(blocks, slot)
      guard block_index >= 0 else {
        raise InvalidField("extensible array record has no owning data block")
      }
      outside_records.push({ record, block_index, })
    }
  }
  if !reclaim && outside_records.is_empty() {
    return (self.bytes, releases)
  }
  let block_removed = Array::make(blocks.length(), false)
  let mut removed_data_count = 0UL
  let mut removed_data_size = 0UL
  let mut removed_realized = 0UL
  if reclaim {
    let all_set_slots_known = info.maximum_set <= total
    for block_index in 0..<blocks.length() {
      if retained_blocks[block_index] {
        continue
      }
      let block = blocks[block_index]
      let slot_start = block.slot_start.reinterpret_as_uint64()
      let slot_end = slot_start + block.count.reinterpret_as_uint64()
      if all_set_slots_known || slot_end <= total {
        block_removed[block_index] = true
        removed_data_count = removed_data_count + 1UL
        removed_data_size = removed_data_size + block.extent
        removed_realized = removed_realized +
          block.count.reinterpret_as_uint64()
        metadata_add_region(releases, block.address, block.extent)
      }
    }
  }
  let super_removed = Array::make(supers.length(), false)
  let mut removed_secondary_count = 0UL
  let mut removed_secondary_size = 0UL
  if reclaim {
    for super_index in 0..<supers.length() {
      let mut kept_child = false
      for block_index in 0..<blocks.length() {
        if blocks[block_index].super_index == super_index &&
          !block_removed[block_index] {
          kept_child = true
        }
      }
      if !kept_child {
        super_removed[super_index] = true
        removed_secondary_count = removed_secondary_count + 1UL
        removed_secondary_size = removed_secondary_size +
          supers[super_index].extent
        metadata_add_region(
          releases,
          supers[super_index].address,
          supers[super_index].extent,
        )
      }
    }
  }
  let mut any_block_kept = false
  for block_index in 0..<blocks.length() {
    if !block_removed[block_index] {
      any_block_kept = true
    }
  }
  let mut any_super_kept = false
  for super_index in 0..<supers.length() {
    if !super_removed[super_index] {
      any_super_kept = true
    }
  }
  let remove_index = reclaim &&
    !index_retained &&
    !any_block_kept &&
    !any_super_kept
  let mut index_changed = false
  let checksums : Array[(Int32, Int32)] = []
  if !remove_index {
    for outside in outside_records {
      if outside.block_index >= 0 {
        if block_removed[outside.block_index] {
          continue
        }
        guard outside.record.metadata_start >= 0 &&
          outside.record.metadata_checksum_offset >= 0 else {
          raise InvalidField("extensible-array slot lacks checksum location")
        }
        clear_shrink_chunk_slot(output, outside.record, absent)
        let region = (
          outside.record.metadata_start,
          outside.record.metadata_checksum_offset,
        )
        if !checksums.contains(region) {
          checksums.push(region)
        }
      } else {
        clear_shrink_chunk_slot(output, outside.record, absent)
        index_changed = true
      }
    }
  }
  for (start, checksum) in checksums {
    patch_metadata_checksum_in_place(output, start, checksum)
  }
  for super_index in 0..<supers.length() {
    if super_removed[super_index] {
      continue
    }
    let secondary = supers[super_index]
    let mut dirty = false
    for block_index in 0..<blocks.length() {
      let block = blocks[block_index]
      if block.super_index == super_index && block_removed[block_index] {
        patch_little_endian_uint(
          output,
          block.pointer_offset,
          offset_size,
          absent,
          "extensible array child data block address",
        )
        if block.bitmap_size > 0 {
          guard block.bitmap_offset >= 0 &&
            block.super_block_index >= 0 &&
            block.bitmap_pages >= 0L &&
            block.bitmap_offset.to_int64() + block.bitmap_size.to_int64() <=
            output.length().to_int64() else {
            raise InvalidField("extensible array page bitmap is out of range")
          }
          let block_pages = block.super_block_index.to_int64() *
            block.bitmap_pages
          for page in 0..<block.bitmap_pages.to_int() {
            let bit = block_pages + page.to_int64()
            let byte_index = (bit / 8L).to_int()
            guard byte_index >= 0 && byte_index < block.bitmap_size else {
              raise InvalidField("extensible array page bitmap is out of range")
            }
            let mask = 0x80 >> (bit % 8L).to_int()
            let position = block.bitmap_offset + byte_index
            output[position] = (output[position].to_int() & (0xFF ^ mask)).to_byte()
          }
        }
        dirty = true
      }
    }
    if dirty {
      patch_metadata_checksum_in_place(
        output,
        secondary.content_start,
        secondary.checksum_offset,
      )
    }
  }
  if !remove_index {
    for block_index in 0..<blocks.length() {
      let block = blocks[block_index]
      if block.super_index < 0 && block_removed[block_index] {
        patch_little_endian_uint(
          output,
          block.pointer_offset,
          offset_size,
          absent,
          "extensible array direct data block address",
        )
        index_changed = true
      }
    }
    for super_index in 0..<supers.length() {
      if super_removed[super_index] {
        patch_little_endian_uint(
          output,
          supers[super_index].pointer_offset,
          offset_size,
          absent,
          "extensible array super block address",
        )
        index_changed = true
      }
    }
    if index_changed {
      patch_metadata_checksum_in_place(
        output,
        structure.index_offset,
        structure.index_checksum_offset,
      )
    }
  }
  let mut header_changed = false
  if remove_index {
    patch_little_endian_uint(
      output,
      info.index_address_offset,
      info.index_address_width,
      absent,
      "extensible array index address",
    )
    metadata_add_region(releases, info.index_address, structure.index_extent)
    header_changed = true
  }
  let new_maximum_set = if remove_index { 0UL } else { maximum_set }
  if new_maximum_set != info.maximum_set {
    patch_little_endian_uint(
      output,
      info.maximum_set_offset,
      length_size,
      new_maximum_set,
      "shrunk extensible-array maximum index",
    )
    header_changed = true
  }
  if removed_secondary_count > 0UL {
    patch_little_endian_uint(
      output,
      info.secondary_block_count_offset,
      length_size,
      shrink_saturating_sub(info.secondary_block_count, removed_secondary_count),
      "shrunk extensible array secondary block count",
    )
    header_changed = true
  }
  if removed_secondary_size > 0UL {
    patch_little_endian_uint(
      output,
      info.secondary_block_size_offset,
      length_size,
      shrink_saturating_sub(info.secondary_block_size, removed_secondary_size),
      "shrunk extensible array secondary block size",
    )
    header_changed = true
  }
  if removed_data_count > 0UL {
    patch_little_endian_uint(
      output,
      info.data_block_count_offset,
      length_size,
      shrink_saturating_sub(info.data_block_count, removed_data_count),
      "shrunk extensible array data block count",
    )
    header_changed = true
  }
  if removed_data_size > 0UL {
    patch_little_endian_uint(
      output,
      info.data_block_size_offset,
      length_size,
      shrink_saturating_sub(info.data_block_size, removed_data_size),
      "shrunk extensible array data block size",
    )
    header_changed = true
  }
  let mut realized_removed = removed_realized
  if remove_index {
    realized_removed = realized_removed + info.config.index_elements.to_uint64()
  }
  if realized_removed > 0UL {
    patch_little_endian_uint(
      output,
      info.realized_elements_offset,
      info.realized_elements_width,
      shrink_saturating_sub(info.realized_elements, realized_removed),
      "shrunk extensible array realized element count",
    )
    header_changed = true
  }
  if header_changed {
    patch_metadata_checksum_in_place(
      output,
      address_to_offset(
        metadata.layout.data_address,
        self.superblock.base_address,
      ),
      info.header_checksum_offset,
    )
  }
  let result = output.unsafe_reinterpret_as_bytes()
  if result == self.bytes && releases.is_empty() {
    return (self.bytes, releases)
  }
  (result, releases)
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
