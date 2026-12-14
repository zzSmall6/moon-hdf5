///|
fn space_allocate_class(
  sections : Array[Hdf5FreeSection],
  size : UInt64,
  alignment : UInt64,
  section_type : Int32,
) -> (UInt64, Array[Hdf5FreeSection])? raise Hdf5Error {
  guard size > 0UL && alignment > 0UL && (alignment & (alignment - 1UL)) == 0UL else {
    raise InvalidArgument(
      "space allocation requires positive size and power-of-two alignment",
    )
  }
  guard section_type >= -1 && section_type <= 2 else {
    raise InvalidField("invalid free-space section class")
  }
  let mut selected = -1
  let mut address = 0UL
  for index in 0..<sections.length() {
    let section = sections[index]
    guard section.section_type >= 0 &&
      section.section_type <= 2 &&
      (section_type < 0 || section.section_type == section_type) &&
      section.size > 0UL &&
      section.address <= 0xFFFFFFFFFFFFFFFFUL - section.size else {
      raise InvalidField("invalid free-space section")
    }
    if section.address <= 0xFFFFFFFFFFFFFFFFUL - (alignment - 1UL) {
      let start = (section.address + alignment - 1UL) & (0UL - alignment)
      let padding = start - section.address
      if padding <= section.size &&
        size <= section.size - padding &&
        (
          selected < 0 ||
          section.size < sections[selected].size ||
          (section.size == sections[selected].size && start < address)
        ) {
        selected = index
        address = start
      }
    }
  }
  if selected < 0 {
    return None
  }
  let remaining : Array[Hdf5FreeSection] = []
  for index in 0..<sections.length() {
    let section = sections[index]
    if index != selected {
      remaining.push(section)
    } else {
      if address > section.address {
        remaining.push({
          address: section.address,
          size: address - section.address,
          section_type: section.section_type,
        })
      }
      let end = address + size
      if end < section.address + section.size {
        remaining.push({
          address: end,
          size: section.address + section.size - end,
          section_type: section.section_type,
        })
      }
    }
  }
  Some((address, remaining))
}

///|
fn space_allocate_exact(
  sections : Array[Hdf5FreeSection],
  address : UInt64,
  size : UInt64,
  section_type : Int32,
) -> Array[Hdf5FreeSection]? raise Hdf5Error {
  guard size > 0UL && address <= 0xFFFFFFFFFFFFFFFFUL - size else {
    raise InvalidArgument("exact metadata allocation range is invalid")
  }
  let end = address + size
  for index in 0..<sections.length() {
    let section = sections[index]
    guard section.size > 0UL &&
      section.address <= 0xFFFFFFFFFFFFFFFFUL - section.size &&
      section.section_type == section_type else {
      continue
    }
    let section_end = section.address + section.size
    if address >= section.address && end <= section_end {
      let remaining : Array[Hdf5FreeSection] = []
      for position in 0..<sections.length() {
        if position != index {
          remaining.push(sections[position])
        } else {
          if address > section.address {
            remaining.push({
              address: section.address,
              size: address - section.address,
              section_type,
            })
          }
          if end < section_end {
            remaining.push({
              address: end,
              size: section_end - end,
              section_type,
            })
          }
        }
      }
      return Some(remaining)
    }
  }
  None
}

///|
fn space_can_merge(
  previous : Hdf5FreeSection,
  section : Hdf5FreeSection,
  page_size : UInt64,
) -> Bool {
  if previous.address + previous.size != section.address ||
    previous.section_type != section.section_type {
    return false
  }
  if previous.section_type != 1 {
    return true
  }
  guard page_size > 0UL else { return false }
  let end = section.address + section.size - 1UL
  previous.address / page_size == end / page_size
}

///|
fn space_coalesce_class(
  sections : Array[Hdf5FreeSection],
  maximum_size : UInt64,
  section_type : Int32,
  page_size : UInt64,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  guard section_type >= 0 && section_type <= 2 else {
    raise InvalidField("invalid free-space section class")
  }
  guard section_type != 1 || page_size > 0UL else {
    raise InvalidField("small free-space sections require a page size")
  }
  let sorted = sections.copy()
  sorted.sort_by(fn(left, right) { left.address.compare(right.address) })
  let result : Array[Hdf5FreeSection] = []
  for section in sorted {
    guard section.section_type == section_type &&
      section.size > 0UL &&
      section.size <= maximum_size &&
      section.address <= 0xFFFFFFFFFFFFFFFFUL - section.size else {
      raise InvalidField("invalid released free-space section")
    }
    if section.section_type == 1 {
      guard section.size < page_size &&
        section.address / page_size ==
        (section.address + section.size - 1UL) / page_size else {
        raise InvalidField("small free-space section crosses a page boundary")
      }
    }
    if result.length() > 0 {
      let previous = result[result.length() - 1]
      guard section.address >= previous.address + previous.size else {
        raise InvalidField("released storage overlaps a free-space section")
      }
      if space_can_merge(previous, section, page_size) {
        guard previous.size <= maximum_size - section.size else {
          raise InvalidField("released free-space section is too large")
        }
        let merged_size = previous.size + section.size
        guard section_type != 1 || merged_size <= page_size else {
          raise InvalidField("small free-space section crosses a page boundary")
        }
        result[result.length() - 1] = {
          address: previous.address,
          size: merged_size,
          section_type,
        }
        continue
      }
    }
    result.push({ address: section.address, size: section.size, section_type, })
  }
  result
}

///|
fn space_validate_regions(
  sections : Array[Hdf5FreeSection],
) -> Unit raise Hdf5Error {
  let sorted = sections.copy()
  sorted.sort_by(fn(left, right) { left.address.compare(right.address) })
  let mut end = 0UL
  for section in sorted {
    guard section.size > 0UL &&
      section.address <= 0xFFFFFFFFFFFFFFFFUL - section.size &&
      section.address >= end else {
      raise InvalidField("live storage regions overlap or overflow")
    }
    end = section.address + section.size
  }
}

///|
fn encode_new_space_sections(
  manager_address : UInt64,
  sections : Array[Hdf5FreeSection],
  maximum_size : UInt64,
  offset_size : Int32,
) -> Bytes raise Hdf5Error {
  guard !sections.is_empty() else {
    raise InvalidArgument("new free-space manager requires sections")
  }
  let sorted = sections.copy()
  sorted.sort_by(fn(left, right) {
    let size_order = left.size.compare(right.size)
    if size_order == 0 {
      left.address.compare(right.address)
    } else {
      size_order
    }
  })
  let buffer = @buffer.Buffer::Buffer()
  buffer.write_bytes(b"FSSE\x00")
  write_uint_width(buffer, manager_address, offset_size)
  let count_width = space_encoding_width(sorted.length().to_uint64())
  let size_width = space_encoding_width(maximum_size)
  let address_width = 8
  let mut index = 0
  while index < sorted.length() {
    let size = sorted[index].size
    let mut end = index + 1
    while end < sorted.length() && sorted[end].size == size {
      end = end + 1
    }
    write_uint_width(buffer, (end - index).to_uint64(), count_width)
    write_uint_width(buffer, size, size_width)
    while index < end {
      let section = sorted[index]
      guard section.section_type >= 0 &&
        section.section_type <= 2 &&
        section.size > 0UL else {
        raise InvalidField("invalid released free-space section")
      }
      write_uint_width(buffer, section.address, address_width)
      buffer.write_byte(section.section_type.to_byte())
      index = index + 1
    }
  }
  let payload = buffer.to_bytes()
  buffer.write_uint_le(metadata_checksum(payload, 0, payload.length()))
  buffer.to_bytes()
}

///|
fn encode_new_space_manager_header(
  total_space : UInt64,
  total_sections : UInt64,
  section_address : UInt64,
  section_size : UInt64,
  offset_size : Int32,
  length_size : Int32,
) -> Bytes {
  let buffer = @buffer.Buffer::Buffer()
  buffer.write_bytes(b"FSHD\x00\x01")
  for value in [total_space, total_sections, total_sections, 0UL] {
    write_uint_width(buffer, value, length_size)
  }
  for value in [3, 80, 120, 63] {
    buffer.write_uint16_le(value.to_uint16())
  }
  write_uint_width(buffer, space_manager_maximum_size(length_size), length_size)
  write_uint_width(buffer, section_address, offset_size)
  write_uint_width(buffer, section_size, length_size)
  write_uint_width(buffer, section_size, length_size)
  let payload = buffer.to_bytes()
  buffer.write_uint_le(metadata_checksum(payload, 0, payload.length()))
  buffer.to_bytes()
}

///|
fn Hdf5File::space_manager_maximum(
  self : Hdf5File,
  manager : Hdf5FreeSpaceManager,
) -> UInt64 raise Hdf5Error {
  let start = address_to_offset(manager.address, self.superblock.base_address)
  read_uint_at(
    self.bytes,
    start + 14 + 4 * self.superblock.length_size,
    self.superblock.length_size,
    true,
  )
}

///|
fn Hdf5File::create_space_manager(
  self : Hdf5File,
  info : Hdf5FileSpaceInfo,
  slot : Int32,
  section_type : Int32,
  sections : Array[Hdf5FreeSection],
  output : FixedArray[Byte],
  tail : @buffer.Buffer,
) -> Unit raise Hdf5Error {
  guard !sections.is_empty() else {
    raise InvalidArgument("new free-space manager requires sections")
  }
  guard can_create_space_manager(info, slot) else {
    raise UnsupportedFeature(
      "free-space manager creation is not supported for this strategy and slot",
    )
  }
  guard space_manager_address(info, slot, self.superblock.offset_size) is None else {
    raise InvalidField("free-space manager is already installed")
  }
  let maximum = space_manager_maximum_size(self.superblock.length_size)
  for section in sections {
    guard section.section_type == section_type &&
      section.size > 0UL &&
      section.size <= maximum else {
      raise InvalidField("invalid new free-space manager section")
    }
  }
  let extension = self.object_header_at(
    self.superblock.superblock_extension_address,
  )
  let message = match extension.first(0x17) {
    Some(message) => message
    None => raise InvalidField("file-space information message is missing")
  }
  let header_size = 18 +
    7 * self.superblock.length_size +
    self.superblock.offset_size
  let manager_offset = next_aligned_tail_start(
    self.bytes.length(),
    tail.length(),
    "create raw free-space manager",
  )
  let manager_address = file_offset_to_stored_address(
    manager_offset,
    self.superblock.base_address,
  )
  let section_offset = next_aligned_tail_start(
    manager_offset.to_int(),
    header_size,
    "create raw free-space sections",
  )
  let section_address = file_offset_to_stored_address(
    section_offset,
    self.superblock.base_address,
  )
  let image = encode_new_space_sections(
    manager_address,
    sections,
    maximum,
    self.superblock.offset_size,
  )
  let mut total_space = 0UL
  for section in sections {
    guard total_space <= 0xFFFFFFFFFFFFFFFFUL - section.size else {
      raise InvalidField("free-space total overflow")
    }
    total_space = total_space + section.size
  }
  let header = encode_new_space_manager_header(
    total_space,
    sections.length().to_uint64(),
    section_address,
    image.length().to_uint64(),
    self.superblock.offset_size,
    self.superblock.length_size,
  )
  guard append_aligned_bytes_to_tail(
      tail,
      self.bytes.length(),
      header,
      "create raw free-space manager",
    ) ==
    manager_offset else {
    raise InvalidField("raw free-space manager placement changed")
  }
  guard append_aligned_bytes_to_tail(
      tail,
      self.bytes.length(),
      image,
      "create raw free-space sections",
    ) ==
    section_offset else {
    raise InvalidField("raw free-space section placement changed")
  }
  let address_offset = if message.data[0] == b'\x00' {
    2 + self.superblock.length_size
  } else {
    5 + 2 * self.superblock.length_size + self.superblock.offset_size
  }
  let slot_offset = address_offset + slot * self.superblock.offset_size
  guard slot_offset + self.superblock.offset_size <= message.data.length() else {
    raise InvalidField("file-space information is missing the manager slot")
  }
  patch_little_endian_uint(
    output,
    message.data_offset + slot_offset,
    self.superblock.offset_size,
    manager_address,
    "free-space manager address",
  )
  if message.data[0] == b'\x01' {
    let final_length = self.bytes.length().to_uint64() +
      tail.length().to_uint64()
    patch_little_endian_uint(
      output,
      message.data_offset + 5 + 2 * self.superblock.length_size,
      self.superblock.offset_size,
      file_offset_to_stored_address(final_length, self.superblock.base_address),
      "file-space allocation boundary",
    )
  }
  if message.checksum_offset >= 0 {
    patch_metadata_checksum_in_place(
      output,
      message.chunk_start,
      message.checksum_offset,
    )
  }
}

///|
fn Hdf5File::write_space_sections(
  self : Hdf5File,
  manager : Hdf5FreeSpaceManager,
  sections : Array[Hdf5FreeSection],
  output : FixedArray[Byte],
  tail : @buffer.Buffer,
) -> Unit raise Hdf5Error {
  let offsets = self.superblock.offset_size
  let lengths = self.superblock.length_size
  let start = address_to_offset(manager.address, self.superblock.base_address)
  let header_size = 18 + 7 * lengths + offsets
  let bits = read_uint_at(self.bytes, start + 12 + 4 * lengths, 2, true).to_int()
  let maximum = read_uint_at(
    self.bytes,
    start + 14 + 4 * lengths,
    lengths,
    true,
  )
  let old_address = read_uint_at(
    self.bytes,
    start + 14 + 5 * lengths,
    offsets,
    true,
  )
  let old_capacity = read_uint_at(
    self.bytes,
    start + 14 + 6 * lengths + offsets,
    lengths,
    true,
  )
  let sorted = sections.copy()
  sorted.sort_by(fn(left, right) {
    let size_order = left.size.compare(right.size)
    if size_order == 0 {
      left.address.compare(right.address)
    } else {
      size_order
    }
  })
  let encoded = @buffer.Buffer::Buffer()
  encoded.write_bytes(b"FSSE\x00")
  write_uint_width(encoded, manager.address, offsets)
  let count_width = space_encoding_width(sorted.length().to_uint64())
  let size_width = space_encoding_width(maximum)
  let mut index = 0
  let mut total = 0UL
  while index < sorted.length() {
    let mut end = index + 1
    while end < sorted.length() && sorted[end].size == sorted[index].size {
      end = end + 1
    }
    write_uint_width(encoded, (end - index).to_uint64(), count_width)
    write_uint_width(encoded, sorted[index].size, size_width)
    while index < end {
      let section = sorted[index]
      write_uint_width(encoded, section.address, (bits + 7) / 8)
      guard section.section_type >= 0 && section.section_type <= 2 else {
        raise InvalidField("invalid free-space section class")
      }
      encoded.write_byte(section.section_type.to_byte())
      guard total <= 0xFFFFFFFFFFFFFFFFUL - section.size else {
        raise InvalidField("free-space total overflow")
      }
      total = total + section.size
      index = index + 1
    }
  }
  if !sorted.is_empty() && (encoded.length() + 4).to_uint64() <= old_capacity {
    writer_write_zeros(encoded, old_capacity.to_int() - encoded.length() - 4)
  }
  encoded.write_uint_le(
    metadata_checksum(encoded.to_bytes(), 0, encoded.length()),
  )
  let image = if sorted.is_empty() { b"" } else { encoded.to_bytes() }
  let (address, capacity) = if image.is_empty() {
    (btree_v1_undefined_address(offsets), 0UL)
  } else if image.length().to_uint64() <= old_capacity {
    let offset = address_to_offset(old_address, self.superblock.base_address)
    output.blit_from_bytes(offset, image, 0, image.length())
    (old_address, old_capacity)
  } else {
    let offset = append_aligned_bytes_to_tail(
      tail,
      self.bytes.length(),
      image,
      "rewrite free-space sections",
    )
    (
      file_offset_to_stored_address(offset, self.superblock.base_address),
      image.length().to_uint64(),
    )
  }
  for
    (field, width, value) in [
      (6, lengths, total),
      (6 + lengths, lengths, sorted.length().to_uint64()),
      (6 + 2 * lengths, lengths, sorted.length().to_uint64()),
      (6 + 3 * lengths, lengths, 0UL),
      (14 + 5 * lengths, offsets, address),
      (14 + 5 * lengths + offsets, lengths, image.length().to_uint64()),
      (14 + 6 * lengths + offsets, lengths, capacity),
    ] {
    patch_little_endian_uint(
      output,
      start + field,
      width,
      value,
      "free-space manager field",
    )
  }
  patch_metadata_checksum_in_place(output, start, start + header_size - 4)
  let extension = self.object_header_at(
    self.superblock.superblock_extension_address,
  )
  let message = extension.first(0x17).unwrap()
  if message.data[0] == b'\x01' {
    let final_length = self.bytes.length().to_uint64() +
      tail.length().to_uint64()
    patch_little_endian_uint(
      output,
      message.data_offset + 5 + 2 * lengths,
      offsets,
      file_offset_to_stored_address(final_length, self.superblock.base_address),
      "file-space allocation boundary",
    )
    if message.checksum_offset >= 0 {
      patch_metadata_checksum_in_place(
        output,
        message.chunk_start,
        message.checksum_offset,
      )
    }
  }
}

///|
/// Mutable view of the persistent metadata and raw-data free-space managers.
/// Paged files have separate small metadata/DRAW managers plus a shared generic
/// large manager; non-paged files have one simple manager for each class. All
/// addresses are stored file addresses.
priv struct RawSpaceState {
  info : Hdf5FileSpaceInfo
  page_size : UInt64
  threshold : UInt64
  all_managers : Array[Hdf5FreeSpaceManager]
  metadata_manager : Hdf5FreeSpaceManager?
  metadata_maximum : UInt64
  mut metadata_sections : Array[Hdf5FreeSection]
  mut metadata_changed : Bool
  direct_manager : Hdf5FreeSpaceManager?
  direct_maximum : UInt64
  mut direct_sections : Array[Hdf5FreeSection]
  mut direct_changed : Bool
  large_manager : Hdf5FreeSpaceManager?
  large_maximum : UInt64
  mut large_sections : Array[Hdf5FreeSection]
  mut large_changed : Bool
}

///|
fn find_space_manager(
  managers : Array[Hdf5FreeSpaceManager],
  address : UInt64?,
) -> Hdf5FreeSpaceManager? {
  let address = match address {
    Some(address) => address
    None => return None
  }
  for manager in managers {
    if manager.address == address {
      return Some(manager)
    }
  }
  None
}

///|
fn Hdf5File::raw_space_state(
  self : Hdf5File,
  info : Hdf5FileSpaceInfo,
) -> RawSpaceState raise Hdf5Error {
  guard supports_persisted_raw_space(info) else {
    raise UnsupportedFeature("persistent aggregate free space is required")
  }
  let offset_size = self.superblock.offset_size
  let page_size = file_space_page_size(info)
  let managers = self.free_space_managers()
  let metadata_address = metadata_space_manager_address(info, offset_size)
  let metadata_manager = find_space_manager(managers, metadata_address)
  if metadata_address is Some(_) && metadata_manager is None {
    raise InvalidField("metadata free-space manager address is unresolved")
  }
  let metadata_section_type = space_manager_section_type(
    info, metadata_space_manager_slot,
  )
  let metadata_maximum = match metadata_manager {
    Some(manager) => {
      guard space_manager_has_valid_sections(
        manager, metadata_section_type, page_size,
      ) else {
        raise UnsupportedFeature(
          "metadata space reuse requires manager-local sections without ghosts",
        )
      }
      self.space_manager_maximum(manager)
    }
    None => space_manager_maximum_size(self.superblock.length_size)
  }
  let direct_address = raw_space_manager_address(info, offset_size)
  let direct_manager = find_space_manager(managers, direct_address)
  if direct_address is Some(_) && direct_manager is None {
    raise InvalidField("raw free-space manager address is unresolved")
  }
  let direct_section_type = space_manager_section_type(
    info, raw_space_manager_slot,
  )
  let direct_maximum = match direct_manager {
    Some(manager) => {
      guard space_manager_has_valid_sections(
        manager, direct_section_type, page_size,
      ) else {
        raise UnsupportedFeature(
          "raw space reuse requires manager-local sections without ghosts",
        )
      }
      self.space_manager_maximum(manager)
    }
    None => space_manager_maximum_size(self.superblock.length_size)
  }
  let large_address = large_raw_space_manager_address(info, offset_size)
  let large_manager = find_space_manager(managers, large_address)
  if large_address is Some(_) && large_manager is None {
    raise InvalidField("large raw free-space manager address is unresolved")
  }
  let large_maximum = match large_manager {
    Some(manager) => {
      guard space_manager_has_valid_sections(manager, 2, page_size) else {
        raise UnsupportedFeature(
          "large raw space reuse requires manager-local sections without ghosts",
        )
      }
      self.space_manager_maximum(manager)
    }
    None => space_manager_maximum_size(self.superblock.length_size)
  }
  {
    info,
    page_size,
    threshold: info.threshold,
    all_managers: managers,
    metadata_manager,
    metadata_maximum,
    metadata_sections: match metadata_manager {
      Some(manager) => manager.sections.copy()
      None => []
    },
    metadata_changed: false,
    direct_manager,
    direct_maximum,
    direct_sections: match direct_manager {
      Some(manager) => manager.sections.copy()
      None => []
    },
    direct_changed: false,
    large_manager,
    large_maximum,
    large_sections: match large_manager {
      Some(manager) => manager.sections.copy()
      None => []
    },
    large_changed: false,
  }
}

///|
fn RawSpaceState::add_direct_section(
  self : RawSpaceState,
  address : UInt64,
  size : UInt64,
) -> Unit raise Hdf5Error {
  let section_type = space_manager_section_type(
    self.info,
    raw_space_manager_slot,
  )
  let sections = self.direct_sections.copy()
  sections.push({ address, size, section_type, })
  self.direct_sections = space_coalesce_class(
    sections,
    self.direct_maximum,
    section_type,
    self.page_size,
  )
  self.direct_changed = true
}

///|
fn RawSpaceState::add_large_section(
  self : RawSpaceState,
  address : UInt64,
  size : UInt64,
) -> Unit raise Hdf5Error {
  let sections = self.large_sections.copy()
  sections.push({ address, size, section_type: 2, })
  self.large_sections = space_coalesce_class(
    sections,
    self.large_maximum,
    2,
    self.page_size,
  )
  self.large_changed = true
}

///|
fn RawSpaceState::add_small_section(
  self : RawSpaceState,
  address : UInt64,
  size : UInt64,
) -> Unit raise Hdf5Error {
  let sections = self.direct_sections.copy()
  sections.push({ address, size, section_type: 1, })
  let normalized = space_coalesce_class(
    sections,
    self.direct_maximum,
    1,
    self.page_size,
  )
  let remaining : Array[Hdf5FreeSection] = []
  let complete_pages : Array[Hdf5FreeSection] = []
  for section in normalized {
    guard section.size <= self.page_size else {
      raise InvalidField("small free-space section crosses a page boundary")
    }
    if section.size == self.page_size {
      complete_pages.push({
        address: section.address,
        size: section.size,
        section_type: 2,
      })
    } else {
      remaining.push(section)
    }
  }
  self.direct_sections = remaining
  self.direct_changed = true
  if !complete_pages.is_empty() {
    let large = self.large_sections.copy()
    for section in complete_pages {
      large.push(section)
    }
    self.large_sections = space_coalesce_class(
      large,
      self.large_maximum,
      2,
      self.page_size,
    )
    self.large_changed = true
  }
}

///|
fn RawSpaceState::add_metadata_small_section(
  self : RawSpaceState,
  address : UInt64,
  size : UInt64,
) -> Unit raise Hdf5Error {
  let sections = self.metadata_sections.copy()
  sections.push({ address, size, section_type: 1, })
  let normalized = space_coalesce_class(
    sections,
    self.metadata_maximum,
    1,
    self.page_size,
  )
  let remaining : Array[Hdf5FreeSection] = []
  let complete_pages : Array[Hdf5FreeSection] = []
  for section in normalized {
    guard section.size <= self.page_size else {
      raise InvalidField("small metadata section crosses a page boundary")
    }
    if section.size == self.page_size {
      complete_pages.push({
        address: section.address,
        size: section.size,
        section_type: 2,
      })
    } else {
      remaining.push(section)
    }
  }
  self.metadata_sections = remaining
  self.metadata_changed = true
  if !complete_pages.is_empty() {
    let large = self.large_sections.copy()
    for section in complete_pages {
      large.push(section)
    }
    self.large_sections = space_coalesce_class(
      large,
      self.large_maximum,
      2,
      self.page_size,
    )
    self.large_changed = true
  }
}

///|
fn RawSpaceState::release(
  self : RawSpaceState,
  address : UInt64,
  size : UInt64,
) -> Unit raise Hdf5Error {
  guard size > 0UL && address <= 0xFFFFFFFFFFFFFFFFUL - size else {
    raise InvalidField("invalid released raw-data region")
  }
  if self.page_size == 0UL {
    self.add_direct_section(address, size)
  } else if size >= self.page_size {
    self.add_large_section(address, size)
  } else {
    self.add_small_section(address, size)
  }
}

///|
fn RawSpaceState::release_metadata(
  self : RawSpaceState,
  address : UInt64,
  size : UInt64,
) -> Unit raise Hdf5Error {
  guard size > 0UL && address <= 0xFFFFFFFFFFFFFFFFUL - size else {
    raise InvalidField("invalid released metadata region")
  }
  if self.page_size == 0UL {
    let sections = self.metadata_sections.copy()
    sections.push({
      address,
      size,
      section_type: space_manager_section_type(
        self.info,
        metadata_space_manager_slot,
      ),
    })
    self.metadata_sections = space_coalesce_class(
      sections,
      self.metadata_maximum,
      space_manager_section_type(self.info, metadata_space_manager_slot),
      0UL,
    )
    self.metadata_changed = true
  } else if size >= self.page_size {
    self.add_large_section(address, size)
  } else {
    self.add_metadata_small_section(address, size)
  }
}

///|
fn RawSpaceState::allocate_metadata(
  self : RawSpaceState,
  size : UInt64,
  alignment : UInt64,
) -> UInt64? raise Hdf5Error {
  guard size > 0UL && alignment > 0UL && (alignment & (alignment - 1UL)) == 0UL else {
    raise InvalidArgument(
      "metadata allocation requires positive size and power-of-two alignment",
    )
  }
  let metadata_type = space_manager_section_type(
    self.info,
    metadata_space_manager_slot,
  )
  if self.page_size == 0UL {
    match
      space_allocate_class(
        self.metadata_sections,
        size,
        alignment,
        metadata_type,
      ) {
      Some((address, remaining)) => {
        self.metadata_sections = remaining
        self.metadata_changed = true
        Some(address)
      }
      None => None
    }
  } else if size >= self.page_size {
    let large_alignment = if alignment > self.page_size {
      alignment
    } else {
      self.page_size
    }
    match space_allocate_class(self.large_sections, size, large_alignment, 2) {
      Some((address, remaining)) => {
        self.large_sections = remaining
        self.large_changed = true
        Some(address)
      }
      None => None
    }
  } else {
    match space_allocate_class(self.metadata_sections, size, alignment, 1) {
      Some((address, remaining)) => {
        self.metadata_sections = remaining
        self.metadata_changed = true
        Some(address)
      }
      None =>
        if alignment > self.page_size {
          match space_allocate_class(self.large_sections, size, alignment, 2) {
            Some((address, remaining)) => {
              self.large_sections = remaining
              self.large_changed = true
              Some(address)
            }
            None => None
          }
        } else {
          match
            space_allocate_class(
              self.large_sections,
              self.page_size,
              self.page_size,
              2,
            ) {
            Some((page, remaining)) => {
              self.large_sections = remaining
              self.large_changed = true
              self.add_metadata_small_section(
                page + size,
                self.page_size - size,
              )
              Some(page)
            }
            None => None
          }
        }
    }
  }
}

///|
fn RawSpaceState::allocate_metadata_at(
  self : RawSpaceState,
  address : UInt64,
  size : UInt64,
) -> Bool raise Hdf5Error {
  let metadata_type = space_manager_section_type(
    self.info,
    metadata_space_manager_slot,
  )
  match
    space_allocate_exact(self.metadata_sections, address, size, metadata_type) {
    Some(remaining) => {
      self.metadata_sections = remaining
      self.metadata_changed = true
      return true
    }
    None => ()
  }
  if self.page_size > 0UL {
    match space_allocate_exact(self.large_sections, address, size, 2) {
      Some(remaining) => {
        self.large_sections = remaining
        self.large_changed = true
        return true
      }
      None => ()
    }
  }
  false
}

///|
fn RawSpaceState::allocate_direct(
  self : RawSpaceState,
  size : UInt64,
  alignment : UInt64,
) -> UInt64? raise Hdf5Error {
  let section_type = space_manager_section_type(
    self.info,
    raw_space_manager_slot,
  )
  let (address, remaining) = match
    space_allocate_class(self.direct_sections, size, alignment, section_type) {
    Some(result) => result
    None => return None
  }
  self.direct_sections = remaining
  self.direct_changed = true
  Some(address)
}

///|
fn RawSpaceState::allocate_page(
  self : RawSpaceState,
  size : UInt64,
  alignment : UInt64,
) -> UInt64? raise Hdf5Error {
  guard self.page_size > 0UL && size < self.page_size else {
    raise InvalidField("invalid paged small allocation")
  }
  let page_alignment = if alignment > self.page_size {
    alignment
  } else {
    self.page_size
  }
  let (page, remaining) = match
    space_allocate_class(self.large_sections, self.page_size, page_alignment, 2) {
    Some(result) => result
    None => return None
  }
  self.large_sections = remaining
  self.large_changed = true
  self.add_small_section(page + size, self.page_size - size)
  Some(page)
}

///|
fn RawSpaceState::allocate(
  self : RawSpaceState,
  size : UInt64,
  alignment : UInt64,
) -> UInt64? raise Hdf5Error {
  guard size > 0UL else { return None }
  if self.page_size == 0UL {
    return self.allocate_direct(size, alignment)
  }
  if size < self.page_size {
    if self.allocate_direct(size, alignment) is Some(address) {
      return Some(address)
    }
    return self.allocate_page(size, alignment)
  }
  let large_alignment = if alignment > self.page_size {
    alignment
  } else {
    self.page_size
  }
  let (address, remaining) = match
    space_allocate_class(self.large_sections, size, large_alignment, 2) {
    Some(result) => result
    None => return None
  }
  self.large_sections = remaining
  self.large_changed = true
  Some(address)
}

///|
fn RawSpaceState::has_backing_space(self : RawSpaceState) -> Bool {
  self.direct_manager is Some(_) ||
  self.large_manager is Some(_) ||
  !self.direct_sections.is_empty() ||
  !self.large_sections.is_empty()
}

///|
fn RawSpaceState::reset(self : RawSpaceState) -> Unit {
  self.metadata_sections = match self.metadata_manager {
    Some(manager) => manager.sections.copy()
    None => []
  }
  self.direct_sections = match self.direct_manager {
    Some(manager) => manager.sections.copy()
    None => []
  }
  self.large_sections = match self.large_manager {
    Some(manager) => manager.sections.copy()
    None => []
  }
  self.metadata_changed = false
  self.direct_changed = false
  self.large_changed = false
}

///|
fn Hdf5File::commit_raw_space_state(
  self : Hdf5File,
  state : RawSpaceState,
  output : FixedArray[Byte],
  tail : @buffer.Buffer,
) -> Unit raise Hdf5Error {
  let metadata_type = space_manager_section_type(
    state.info,
    metadata_space_manager_slot,
  )
  let metadata = space_coalesce_class(
    state.metadata_sections,
    state.metadata_maximum,
    metadata_type,
    state.page_size,
  ).filter(section => section.size >= state.threshold)
  match state.metadata_manager {
    Some(manager) =>
      if state.metadata_changed {
        self.write_space_sections(manager, metadata, output, tail)
      }
    None =>
      if !metadata.is_empty() {
        self.create_space_manager(
          state.info,
          metadata_space_manager_slot,
          metadata_type,
          metadata,
          output,
          tail,
        )
      }
  }
  let direct_type = space_manager_section_type(
    state.info,
    raw_space_manager_slot,
  )
  let direct = space_coalesce_class(
    state.direct_sections,
    state.direct_maximum,
    direct_type,
    state.page_size,
  ).filter(section => section.size >= state.threshold)
  match state.direct_manager {
    Some(manager) =>
      if state.direct_changed {
        self.write_space_sections(manager, direct, output, tail)
      }
    None =>
      if !direct.is_empty() {
        self.create_space_manager(
          state.info,
          raw_space_manager_slot,
          direct_type,
          direct,
          output,
          tail,
        )
      }
  }
  if state.page_size > 0UL {
    let large = space_coalesce_class(
      state.large_sections,
      state.large_maximum,
      2,
      state.page_size,
    ).filter(section => section.size >= state.threshold)
    match state.large_manager {
      Some(manager) =>
        if state.large_changed {
          self.write_space_sections(manager, large, output, tail)
        }
      None =>
        if !large.is_empty() {
          self.create_space_manager(
            state.info,
            paged_large_space_manager_slot,
            2,
            large,
            output,
            tail,
          )
        }
    }
  }
}

///|
fn Hdf5File::reuse_contiguous_space(
  self : Hdf5File,
  payload : Bytes,
  output : FixedArray[Byte],
  tail : @buffer.Buffer,
  released : Hdf5FreeSection?,
  alignment : UInt64,
) -> UInt64? raise Hdf5Error {
  if payload.is_empty() {
    return None
  }
  let info = match self.file_space_info() {
    Some(info) if supports_persisted_raw_space(info) => info
    _ => return None
  }
  let state = self.raw_space_state(info)
  if released is Some(live) {
    guard !state.all_managers.any(item => {
      item.sections.any(section => {
        section.address < live.address + live.size &&
        live.address < section.address + section.size
      })
    }) else {
      raise InvalidField("live dataset storage overlaps recorded free space")
    }
  }
  let destination = match
    state.allocate(payload.length().to_uint64(), alignment) {
    Some(address) => address
    None => return None
  }
  if released is Some(section) {
    state.release(section.address, section.size)
  }
  self.commit_raw_space_state(state, output, tail)
  let absolute = address_to_offset(destination, self.superblock.base_address)
  output.blit_from_bytes(absolute, payload, 0, payload.length())
  Some(absolute.to_uint64())
}

///|
/// Moves allocated internal contiguous data or explicit-index chunks into
/// persisted raw-data free sections and returns previous storage to the manager.
/// When no raw-data manager is installed, payloads are appended at an aligned
/// tail location and the old storage creates a new manager.
/// Shapes, values, references, attributes and object addresses are preserved.
/// Requires a bytes-backed file with a persistent aggregate strategy and a
/// suitable free section or no raw-data manager. This does not shrink the file
/// or reclaim old heaps.
pub fn Hdf5File::relocate_dataset_storage(
  self : Hdf5File,
  path : String,
  alignment~ : UInt64 = 8UL,
) -> Bytes raise Hdf5Error {
  guard self.source is None else {
    raise InvalidArgument("storage relocation requires a bytes-backed Hdf5File")
  }
  guard alignment > 0UL &&
    alignment <= 0x40000000UL &&
    (alignment & (alignment - 1UL)) == 0UL &&
    self.superblock.base_address % alignment == 0UL else {
    raise InvalidArgument("invalid storage relocation alignment")
  }
  let node = self.resolve(path)
  guard node.kind == Dataset else {
    raise InvalidArgument("storage relocation requires a dataset")
  }
  let header = self.object_header_at(node.address)
  let metadata = self.read_dataset_metadata(path)
  if metadata.layout.kind() == Chunked {
    return self.relocate_chunk_storage(header, metadata, alignment)
  }
  let absent = btree_v1_undefined_address(self.superblock.offset_size)
  guard metadata.layout.kind() == Contiguous &&
    metadata.layout.data_address != absent &&
    header.first(msg_external_data_files) is None &&
    header.first(msg_filter_pipeline) is None &&
    metadata.layout.data_size > 0UL &&
    metadata.layout.data_size <= 0x7FFFFFFFUL else {
    raise UnsupportedFeature(
      "storage relocation requires allocated internal contiguous data",
    )
  }
  let payload = self.space_read(
    metadata.layout.data_address,
    metadata.layout.data_size.to_int(),
  )
  let output = self.bytes.to_fixedarray()
  let tail = @buffer.Buffer::Buffer()
  let released = {
    address: metadata.layout.data_address,
    size: metadata.layout.data_size,
    section_type: 0,
  }
  let offset = match
    self.reuse_contiguous_space(
      payload,
      output,
      tail,
      Some(released),
      alignment,
    ) {
    Some(offset) => offset
    None => {
      let info = match self.file_space_info() {
        Some(info) if supports_persisted_raw_space(info) => info
        _ =>
          raise UnsupportedFeature(
            "no suitable persisted aggregate raw-data free section",
          )
      }
      let raw = self.raw_space_state(info)
      guard !raw.has_backing_space() else {
        raise UnsupportedFeature(
          "no suitable persisted aggregate raw-data free section",
        )
      }
      guard !raw.all_managers.any(manager => {
        manager.sections.any(section => {
          released.address < section.address + section.size &&
          section.address < released.address + released.size
        })
      }) else {
        raise InvalidField("live dataset storage overlaps recorded free space")
      }
      let absolute = append_aligned_bytes_to_tail_with_alignment(
        tail,
        self.bytes.length(),
        payload,
        alignment,
        "relocate contiguous storage",
      )
      raw.release(released.address, released.size)
      self.commit_raw_space_state(raw, output, tail)
      absolute
    }
  }
  patch_little_endian_uint(
    output,
    metadata.layout.data_address_offset,
    metadata.layout.data_address_width,
    file_offset_to_stored_address(offset, self.superblock.base_address),
    "relocated contiguous address",
  )
  let message = header.first(msg_data_layout).unwrap()
  if message.checksum_offset >= 0 {
    patch_metadata_checksum_in_place(
      output,
      message.chunk_start,
      message.checksum_offset,
    )
  }
  self.finish_appended_image(output, tail)
}
