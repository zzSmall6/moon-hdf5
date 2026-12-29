///|
/// File-space allocation strategy recorded in the superblock extension.
#derive(Eq, @debug.Debug)
pub(all) enum Hdf5FileSpaceStrategy {
  FsmAggregate
  Paged
  Aggregate
  Unmanaged
}

///|
pub extend Hdf5FileSpaceStrategy with Eq::{not_equal, equal}

///|
pub extend Hdf5FileSpaceStrategy with @debug.Debug::{to_repr}

///|
/// Explicit file-space settings. Manager slots follow HDF5 memory-type order
/// (six legacy slots or twelve version-1 slots); undefined addresses use the
/// file's address width. Absent settings use the HDF5 defaults.
#derive(@debug.Debug)
pub(all) struct Hdf5FileSpaceInfo {
  strategy : Hdf5FileSpaceStrategy
  persistent : Bool
  threshold : UInt64
  page_size : UInt64
  manager_addresses : Array[UInt64]
}

///|
pub extend Hdf5FileSpaceInfo with @debug.Debug::{to_repr}

///|
let metadata_space_manager_slot : Int32 = 0

///|
let raw_space_manager_slot : Int32 = 2

///|
let paged_large_space_manager_slot : Int32 = 6

///|
/// Returns one persisted manager address. File-space messages store six or
/// twelve manager slots in H5F_mem_t / H5F_mem_page_t order. Undefined slots
/// have no manager yet.
fn space_manager_address(
  info : Hdf5FileSpaceInfo,
  slot : Int32,
  offset_size : Int32,
) -> UInt64? {
  if slot < 0 || slot >= info.manager_addresses.length() {
    return None
  }
  let address = info.manager_addresses[slot]
  if address == btree_v1_undefined_address(offset_size) {
    None
  } else {
    Some(address)
  }
}

///|
/// Returns the persisted file-space manager used for reusable metadata.
fn metadata_space_manager_address(
  info : Hdf5FileSpaceInfo,
  offset_size : Int32,
) -> UInt64? {
  space_manager_address(info, metadata_space_manager_slot, offset_size)
}

///|
/// Returns the persisted DRAW manager address. In a paged file this is the
/// manager for small raw-data allocations.
fn raw_space_manager_address(
  info : Hdf5FileSpaceInfo,
  offset_size : Int32,
) -> UInt64? {
  space_manager_address(info, raw_space_manager_slot, offset_size)
}

///|
/// Returns the generic large manager used by paged aggregation. It handles raw
/// allocations of at least one page.
fn large_raw_space_manager_address(
  info : Hdf5FileSpaceInfo,
  offset_size : Int32,
) -> UInt64? {
  if info.strategy != Paged || !info.persistent {
    return None
  }
  space_manager_address(info, paged_large_space_manager_slot, offset_size)
}

///|
fn supports_persisted_raw_space(info : Hdf5FileSpaceInfo) -> Bool {
  info.persistent && (info.strategy == FsmAggregate || info.strategy == Paged)
}

///|
fn can_create_space_manager(info : Hdf5FileSpaceInfo, slot : Int32) -> Bool {
  guard info.persistent else { return false }
  match info.strategy {
    FsmAggregate =>
      slot == metadata_space_manager_slot || slot == raw_space_manager_slot
    Paged =>
      slot == metadata_space_manager_slot ||
      slot == raw_space_manager_slot ||
      slot == paged_large_space_manager_slot
    _ => false
  }
}

///|
fn file_space_page_size(info : Hdf5FileSpaceInfo) -> UInt64 {
  if info.strategy == Paged && info.persistent {
    info.page_size
  } else {
    0UL
  }
}

///|
fn space_manager_section_type(info : Hdf5FileSpaceInfo, slot : Int32) -> Int32 {
  if info.strategy != Paged || !info.persistent {
    0
  } else if slot == paged_large_space_manager_slot {
    2
  } else {
    1
  }
}

///|
fn space_manager_has_valid_sections(
  manager : Hdf5FreeSpaceManager,
  section_type : Int32,
  page_size : UInt64,
) -> Bool {
  manager.ghost_sections == 0UL &&
  manager.sections.all(section => {
    section.size > 0UL &&
    section.section_type == section_type &&
    (
      section_type != 1 ||
      (
        section.size < page_size &&
        section.address / page_size ==
        (section.address + section.size - 1UL) / page_size
      )
    )
  })
}

///|
fn space_manager_maximum_size(length_size : Int32) -> UInt64 {
  if length_size >= 8 {
    0x7FFFFFFFFFFFFFFFUL
  } else {
    (1UL << (8 * length_size)) - 1UL
  }
}

///|
/// A persisted free region; addresses are relative to the file's base address.
#derive(Eq, @debug.Debug)
pub(all) struct Hdf5FreeSection {
  address : UInt64
  size : UInt64
  section_type : Int32
}

///|
pub extend Hdf5FreeSection with Eq::{not_equal, equal}

///|
pub extend Hdf5FreeSection with @debug.Debug::{to_repr}

///|
/// One file-space manager and its validated serialized sections.
#derive(@debug.Debug)
pub(all) struct Hdf5FreeSpaceManager {
  address : UInt64
  total_space : UInt64
  total_sections : UInt64
  ghost_sections : UInt64
  sections : Array[Hdf5FreeSection]
}

///|
pub extend Hdf5FreeSpaceManager with @debug.Debug::{to_repr}

///|
fn Hdf5File::space_read(
  self : Hdf5File,
  address : UInt64,
  length : Int32,
) -> Bytes raise Hdf5Error {
  let absolute = source_address_to_offset(address, self.superblock.base_address)
  guard absolute <= self.superblock.end_of_file_address &&
    length >= 0 &&
    length.to_uint64() <= self.superblock.end_of_file_address - absolute else {
    raise InvalidField("free-space metadata lies outside the file")
  }
  match self.source {
    Some(source) => source.read_at(absolute, length)
    None => Hdf5Source::read_at(self.bytes, absolute, length)
  }
}

///|
/// Reads explicit file-space settings, or None when no settings are stored.
pub fn Hdf5File::file_space_info(
  self : Hdf5File,
) -> Hdf5FileSpaceInfo? raise Hdf5Error {
  let superblock = self.superblock
  let absent = 0xFFFFFFFFFFFFFFFFUL >> ((8 - superblock.offset_size) * 8)
  if superblock.version < 2 || superblock.superblock_extension_address == absent {
    return None
  }
  let header = self.object_header_at(superblock.superblock_extension_address)
  let messages = header.find(0x17)
  guard messages.length() <= 1 else {
    raise InvalidField("duplicate file-space information message")
  }
  if messages.is_empty() {
    return None
  }
  let reader = Reader::new(messages[0].data)
  let version = reader.read_u8().to_int()
  guard version == 0 || version == 1 else {
    raise UnsupportedFeature("file-space information version")
  }
  let encoded_strategy = reader.read_u8().to_int()
  let (strategy, persistent) = if version == 0 {
    match encoded_strategy {
      1 => (FsmAggregate, true)
      2 => (FsmAggregate, false)
      3 => (Aggregate, false)
      4 => (Unmanaged, false)
      _ => raise InvalidField("invalid legacy file-space strategy")
    }
  } else {
    let strategy = match encoded_strategy {
      0 => FsmAggregate
      1 => Paged
      2 => Aggregate
      3 => Unmanaged
      _ => raise InvalidField("invalid file-space strategy")
    }
    let persist = reader.read_u8().to_int()
    guard persist <= 1 else {
      raise InvalidField("invalid file-space persistence flag")
    }
    (strategy, persist == 1)
  }
  guard !persistent || strategy == FsmAggregate || strategy == Paged else {
    raise InvalidField("file-space strategy cannot persist managers")
  }
  let threshold = reader.read_uint_le(superblock.length_size)
  let page_size = if version == 1 {
    let size = reader.read_uint_le(superblock.length_size)
    let _page_end_threshold = reader.read_u16_le()
    let _previous_eoa = reader.read_uint_le(superblock.offset_size)
    guard size >= 512UL && (size & (size - 1UL)) == 0UL else {
      raise InvalidField("invalid file-space page size")
    }
    size
  } else {
    4096UL
  }
  let manager_addresses : Array[UInt64] = []
  if persistent {
    let count = if version == 0 { 6 } else { 12 }
    for _index in 0..<count {
      manager_addresses.push(reader.read_uint_le(superblock.offset_size))
    }
  }
  Some({ strategy, persistent, threshold, page_size, manager_addresses, })
}

///|
fn space_encoding_width(value : UInt64) -> Int32 {
  let mut width = 1
  let mut remaining = value >> 8
  while remaining != 0UL {
    width = width + 1
    remaining = remaining >> 8
  }
  width
}

///|
/// Parsed free-space manager header shared by root file-space managers and
/// fractal-heap internal free-space managers.
priv struct FreeSpaceManagerHeader {
  address : UInt64
  client : Int32
  length_size : Int32
  total_space : UInt64
  total_sections : UInt64
  serialized_sections : UInt64
  ghost_sections : UInt64
  classes : Int32
  address_bits : Int32
  maximum_size : UInt64
  section_address : UInt64
  section_size : UInt64
  allocated_size : UInt64
}

///|
fn free_space_manager_header_size(
  offset_size : Int32,
  length_size : Int32,
) -> Int32 {
  18 + 7 * length_size + offset_size
}

///|
fn parse_source_free_space_manager_header(
  source : &Hdf5Source,
  address : UInt64,
  offset_size : Int32,
  length_size : Int32,
  base_address : UInt64,
  expected_client : Int32,
) -> FreeSpaceManagerHeader raise Hdf5Error {
  let header_size = free_space_manager_header_size(offset_size, length_size)
  let absolute = source_address_to_offset(address, base_address)
  let file_size = source.length()
  guard absolute <= file_size && header_size.to_uint64() <= file_size - absolute else {
    raise InvalidField("free-space manager header lies outside the file")
  }
  let bytes = source.read_at(absolute, header_size)
  verify_metadata_checksum(
    bytes,
    0,
    header_size - metadata_checksum_size,
    "free-space manager",
  )
  let reader = Reader::new(bytes)
  guard reader.read_bytes(4) == b"FSHD" else {
    raise InvalidField("invalid free-space manager signature")
  }
  guard reader.read_u8() == b'\x00' else {
    raise UnsupportedFeature("free-space manager version")
  }
  let client = reader.read_u8().to_int()
  guard client == expected_client else {
    if expected_client == 1 {
      raise UnsupportedFeature("free-space manager is not a file-space client")
    } else {
      raise InvalidField("free-space manager client mismatch")
    }
  }
  let total_space = reader.read_uint_le(length_size)
  let total_sections = reader.read_uint_le(length_size)
  let serialized_sections = reader.read_uint_le(length_size)
  let ghost_sections = reader.read_uint_le(length_size)
  let classes = reader.read_u16_le().to_int()
  let _shrink = reader.read_u16_le()
  let _expand = reader.read_u16_le()
  let address_bits = reader.read_u16_le().to_int()
  let maximum_size = reader.read_uint_le(length_size)
  let section_address = reader.read_uint_le(offset_size)
  let section_size = reader.read_uint_le(length_size)
  let allocated_size = reader.read_uint_le(length_size)
  guard reader.remaining() == metadata_checksum_size else {
    raise InvalidField("free-space manager header size mismatch")
  }
  let maximum_classes = if expected_client == 0 { 4 } else { 3 }
  guard classes >= 1 &&
    classes <= maximum_classes &&
    address_bits >= 1 &&
    address_bits <= 64 &&
    maximum_size > 0UL &&
    serialized_sections <= total_sections &&
    ghost_sections == total_sections - serialized_sections &&
    section_size <= allocated_size else {
    raise InvalidField("invalid free-space manager dimensions or counts")
  }
  if serialized_sections > 0UL {
    guard allocated_size > 0UL &&
      section_address != heap_undefined_address(offset_size) &&
      section_size >= (9 + offset_size).to_uint64() &&
      section_size <= 0x7FFFFFFFUL else {
      raise InvalidField("invalid free-space section image size")
    }
  }
  let section_absolute = if allocated_size > 0UL {
    source_address_to_offset(section_address, base_address)
  } else {
    0UL
  }
  guard allocated_size == 0UL ||
    (
      section_absolute <= file_size &&
      allocated_size <= file_size - section_absolute
    ) else {
    raise InvalidField("free-space section allocation lies outside the file")
  }
  {
    address,
    client,
    length_size,
    total_space,
    total_sections,
    serialized_sections,
    ghost_sections,
    classes,
    address_bits,
    maximum_size,
    section_address,
    section_size,
    allocated_size,
  }
}

///|
/// Validates the serialized section image belonging to a free-space manager
/// header and returns its decoded sections.
///
/// File-space managers store addresses relative to the HDF5 base address and
/// must fit between `range_start` and `range_end`. Fractal-heap internal
/// managers store offsets within the heap managed address space, so their
/// sections are checked against `range_end` without base translation.
fn verify_free_space_section_image(
  source : &Hdf5Source,
  header : FreeSpaceManagerHeader,
  offset_size : Int32,
  base_address : UInt64,
  range_start : UInt64,
  range_end : UInt64,
  fractal_heap_offset_size~ : Int32? = None,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  guard header.serialized_sections > 0UL &&
    header.section_size >= (9 + offset_size).to_uint64() &&
    header.section_size <= 0x7FFFFFFFUL else {
    raise InvalidField("invalid free-space section image size")
  }
  let absolute = source_address_to_offset(header.section_address, base_address)
  let file_size = source.length()
  guard absolute <= file_size &&
    header.allocated_size <= file_size - absolute &&
    header.section_size <= file_size - absolute else {
    raise InvalidField("free-space section allocation lies outside the file")
  }
  if header.client == 1 {
    guard absolute <= range_end &&
      header.allocated_size <= range_end - absolute &&
      header.section_size <= range_end - absolute else {
      raise InvalidField("free-space section allocation lies outside the file")
    }
  }
  let image = source.read_at(absolute, header.section_size.to_int())
  verify_metadata_checksum(
    image,
    0,
    image.length() - metadata_checksum_size,
    "free-space sections",
  )
  let cursor = Reader::new(image).sub(
    0,
    image.length() - metadata_checksum_size,
  )
  guard cursor.read_bytes(4) == b"FSSE" else {
    raise InvalidField("invalid free-space sections signature")
  }
  guard cursor.read_u8() == b'\x00' else {
    raise UnsupportedFeature("free-space section version")
  }
  guard cursor.read_uint_le(offset_size) == header.address else {
    raise InvalidField("free-space section owner mismatch")
  }
  let sections : Array[Hdf5FreeSection] = []
  let count_width = space_encoding_width(header.serialized_sections)
  let size_width = space_encoding_width(header.maximum_size)
  let offset_width = (header.address_bits + 7) / 8
  let heap_offset_size = if header.client == 0 {
    match fractal_heap_offset_size {
      Some(size) if size > 0 && size <= 8 => size
      _ =>
        raise InvalidField(
          "fractal-heap section image is missing its heap offset width",
        )
    }
  } else {
    0
  }
  let mut seen = 0UL
  let mut sum = 0UL
  let mut previous_size = 0UL
  while seen < header.serialized_sections {
    let count = cursor.read_var_uint_le(count_width)
    let size = cursor.read_var_uint_le(size_width)
    guard count > 0UL &&
      count <= header.serialized_sections - seen &&
      size > previous_size &&
      size <= header.maximum_size &&
      count <= cursor.remaining().to_uint64() / (offset_width + 1).to_uint64() else {
      raise InvalidField("invalid free-space section size group")
    }
    previous_size = size
    for _index in 0..<count.to_int() {
      let start = cursor.read_var_uint_le(offset_width)
      let section_type = cursor.read_u8().to_int()
      guard section_type < header.classes else {
        raise InvalidField("invalid free-space section class")
      }
      if header.client == 0 {
        if section_type == 1 {
          guard cursor.remaining().to_uint64() >=
            (heap_offset_size + 6).to_uint64() else {
            raise InvalidField("fractal-heap first-row section is truncated")
          }
          let _indirect_block_offset = cursor.read_uint_le(heap_offset_size)
          let _row = cursor.read_u16_le()
          let _column = cursor.read_u16_le()
          let entry_count = cursor.read_u16_le().to_int()
          guard entry_count > 0 else {
            raise InvalidField("fractal-heap first-row section is empty")
          }
        } else if section_type != 0 {
          raise InvalidField(
            "ghost fractal-heap section appears in the serialized image",
          )
        }
      }
      if header.client == 1 {
        let section_absolute = source_address_to_offset(start, base_address)
        guard section_absolute >= range_start &&
          section_absolute <= range_end &&
          size <= range_end - section_absolute &&
          sum <= 0xFFFFFFFFFFFFFFFFUL - size else {
          raise InvalidField("free-space section lies outside the file")
        }
      } else {
        guard start <= range_end &&
          size <= range_end - start &&
          sum <= 0xFFFFFFFFFFFFFFFFUL - size else {
          raise InvalidField("free-space section lies outside its heap")
        }
      }
      sum = sum + size
      sections.push({ address: start, size, section_type, })
    }
    seen = seen + count
  }
  for _index in 0..<cursor.remaining() {
    guard cursor.read_u8() == b'\x00' else {
      raise InvalidField("free-space section image has nonzero padding")
    }
  }
  guard (header.ghost_sections == 0UL && sum == header.total_space) ||
    (header.ghost_sections > 0UL && sum <= header.total_space) else {
    raise InvalidField("free-space section total mismatch")
  }
  sections.sort_by(fn(left, right) { left.address.compare(right.address) })
  let mut end = 0UL
  let header_bytes = free_space_manager_header_size(
    offset_size,
    header.length_size,
  ).to_uint64()
  for section in sections {
    guard section.address >= end else {
      raise InvalidField("overlapping free-space sections")
    }
    end = section.address + section.size
    if header.client == 1 {
      guard !(section.address < header.address + header_bytes &&
        header.address < end) &&
        !(header.allocated_size > 0UL &&
        section.address < header.section_address + header.allocated_size &&
        header.section_address < end) else {
        raise InvalidField("free-space section overlaps its manager metadata")
      }
    }
  }
  sections
}

///|
fn Hdf5File::read_free_space_manager(
  self : Hdf5File,
  address : UInt64,
) -> Hdf5FreeSpaceManager raise Hdf5Error {
  let superblock = self.superblock
  let header_size = free_space_manager_header_size(
    superblock.offset_size,
    superblock.length_size,
  )
  self.space_read(address, header_size) |> ignore
  let header = parse_source_free_space_manager_header(
    self.metadata_source(),
    address,
    superblock.offset_size,
    superblock.length_size,
    superblock.base_address,
    1,
  )
  let sections = if header.serialized_sections > 0UL {
    verify_free_space_section_image(
      self.metadata_source(),
      header,
      superblock.offset_size,
      superblock.base_address,
      superblock.superblock_end.to_uint64(),
      superblock.end_of_file_address,
    )
  } else {
    guard header.ghost_sections > 0UL || header.total_space == 0UL else {
      raise InvalidField("empty free-space manager has nonzero space")
    }
    []
  }
  {
    address: header.address,
    total_space: header.total_space,
    total_sections: header.total_sections,
    ghost_sections: header.ghost_sections,
    sections,
  }
}

///|
/// Reads persisted file-space managers. This does not discover untracked holes
/// or include transient aggregator space, and does not change the file.
pub fn Hdf5File::free_space_managers(
  self : Hdf5File,
) -> Array[Hdf5FreeSpaceManager] raise Hdf5Error {
  let available = match self.source {
    Some(source) => source.length()
    None => self.bytes.length().to_uint64()
  }
  guard self.superblock.end_of_file_address <= available else {
    raise UnexpectedEof(available.reinterpret_as_int64())
  }
  let result : Array[Hdf5FreeSpaceManager] = []
  let info = match self.file_space_info() {
    Some(info) => info
    None => return result
  }
  let absent = 0xFFFFFFFFFFFFFFFFUL >> ((8 - self.superblock.offset_size) * 8)
  for address in info.manager_addresses {
    if address != absent && !result.any(manager => manager.address == address) {
      result.push(self.read_free_space_manager(address))
    }
  }
  let metadata_regions : Array[(UInt64, UInt64)] = []
  let header_size = 18 +
    7 * self.superblock.length_size +
    self.superblock.offset_size
  for manager in result {
    metadata_regions.push((manager.address, header_size.to_uint64()))
    let header = self.space_read(manager.address, header_size)
    let reader = Reader::at(header, 14 + 5 * self.superblock.length_size)
    let address = reader.read_uint_le(self.superblock.offset_size)
    let _used_size = reader.read_uint_le(self.superblock.length_size)
    let allocated_size = reader.read_uint_le(self.superblock.length_size)
    if allocated_size > 0UL {
      metadata_regions.push((address, allocated_size))
    }
  }
  let all : Array[Hdf5FreeSection] = []
  for manager in result {
    for section in manager.sections {
      guard !metadata_regions.any(region => {
        section.address < region.0 + region.1 &&
        region.0 < section.address + section.size
      }) else {
        raise InvalidField("free-space section overlaps manager metadata")
      }
      all.push(section)
    }
  }
  all.sort_by(fn(left, right) { left.address.compare(right.address) })
  let mut end = 0UL
  for section in all {
    guard section.address >= end else {
      raise InvalidField("overlapping sections across free-space managers")
    }
    end = section.address + section.size
  }
  result
}
