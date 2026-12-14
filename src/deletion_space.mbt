///|
/// Returns the size of the dense chunk array used by an implicit index.
///
/// Implicit storage reserves one chunk slot for every coordinate in the
/// maximum chunk grid, including slots outside the current extent.
fn implicit_chunk_storage_size(
  layout : DataLayout,
  dataspace : Dataspace,
  datatype : Datatype,
) -> UInt64? {
  let rank = dataspace.dimensions.length()
  guard dataspace.kind == Simple &&
    rank > 0 &&
    layout.chunk_dimensions.length() == rank &&
    dataspace.maximum_dimensions.length() == rank else {
    return None
  }
  let chunk_size = chunk_byte_size(layout.chunk_dimensions, datatype.size).to_int64() catch {
    _ => return None
  }
  guard chunk_size > 0 else { return None }
  let mut total = 1L
  for axis in 0..<rank {
    let maximum = dataspace.maximum_dimensions[axis]
    let width = layout.chunk_dimensions[axis].to_int64()
    guard maximum <= 0x7FFFFFFFUL && width > 0 else { return None }
    let grid = (maximum.reinterpret_as_int64() + width - 1) / width
    guard grid > 0 && total <= 0x7FFFFFFFL / grid else { return None }
    total = total * grid
  }
  guard total <= 0x7FFFFFFFL / chunk_size else { return None }
  Some((total * chunk_size).reinterpret_as_uint64())
}

///|
fn implicit_chunk_slot_record(
  address : UInt64,
  size : UInt64,
) -> RawChunkRecord {
  {
    offsets: [],
    address,
    size,
    mask: 0U,
    address_offset: -1,
    address_width: 0,
    stored_size_offset: -1,
    stored_size_width: 0,
    mask_offset: -1,
    metadata_start: -1,
    metadata_checksum_offset: -1,
    page: None,
    missing_block_index: -1,
  }
}

///|
fn Hdf5File::deletion_raw_sections(
  self : Hdf5File,
  header : ObjectHeader,
  metadata : DatasetMetadata,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  if datatype_contains_vlen(metadata.datatype) ||
    header.first(msg_external_data_files) is Some(_) {
    return []
  }
  let absent = btree_v1_undefined_address(self.superblock.offset_size)
  match metadata.layout.kind() {
    Contiguous =>
      if metadata.layout.data_address == absent ||
        metadata.layout.data_size == 0UL {
        []
      } else {
        [
          {
            address: metadata.layout.data_address,
            size: metadata.layout.data_size,
            section_type: 0,
          },
        ]
      }
    Chunked => {
      let records = match metadata.layout.chunk_index {
        Implicit =>
          if metadata.layout.data_address == absent ||
            header.first(msg_filter_pipeline) is Some(_) {
            []
          } else {
            match
              implicit_chunk_storage_size(
                metadata.layout,
                metadata.dataspace,
                metadata.datatype,
              ) {
              Some(size) if size > 0UL =>
                [implicit_chunk_slot_record(metadata.layout.data_address, size)]
              _ => []
            }
          }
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
        _ => {
          let filters = match header.first(msg_filter_pipeline) {
            Some(message) =>
              parse_filters(message, custom_filters=self.custom_filters)
            None => []
          }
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
      }
      records
      .filter(record => record.address != absent)
      .map(record => {
        address: record.address,
        size: record.size,
        section_type: 0,
      })
    }
    _ => []
  }
}

///|
fn Hdf5File::prepare_deleted_storage(
  self : Hdf5File,
  target : Hdf5Node,
) -> ChunkSpacePatch? raise Hdf5Error {
  if target.kind != Dataset {
    return None
  }
  let info = match self.file_space_info() {
    Some(info) if supports_persisted_raw_space(info) => info
    _ => return None
  }
  let raw = self.raw_space_state(info)
  let header = self.object_header_at(target.address)
  let metadata = read_dataset_metadata(
    header,
    self.superblock.offset_size,
    self.superblock.length_size,
  )
  let released = self.deletion_raw_sections(header, metadata)
  if released.is_empty() {
    return None
  }
  let nodes = self.walk()
  let paths = ["/"]
  let addresses = [self.root_address()]
  for node in nodes {
    if node.kind == Unknown {
      return None
    }
    if !addresses.contains(node.address) {
      addresses.push(node.address)
      paths.push(node.path)
    }
  }
  for path in paths {
    for attribute in self.attributes(path) {
      if datatype_contains_reference(attribute.datatype) {
        return None
      }
    }
    let node = self.resolve(path)
    if node.kind == Dataset {
      let other_header = self.object_header_at(node.address)
      let other = self.read_dataset_metadata(path)
      if datatype_contains_reference(other.datatype) {
        return None
      }
      if node.address != target.address {
        if datatype_contains_vlen(other.datatype) ||
          other.layout.kind() == Virtual {
          return None
        }
        let live = self.deletion_raw_sections(other_header, other)
        guard !live.any(region => {
          released.any(section => {
            section.address < region.address + region.size &&
            region.address < section.address + section.size
          })
        }) else {
          raise InvalidField("deleted dataset storage overlaps another dataset")
        }
      }
    }
  }
  space_validate_regions(released)
  for section in released {
    guard section.size <= 0x7FFFFFFFUL else {
      raise InvalidField("deleted dataset storage is too large")
    }
    self.space_read(section.address, section.size.to_int()) |> ignore
    guard !raw.all_managers.any(item => {
      item.sections.any(free => {
        section.address < free.address + free.size &&
        free.address < section.address + section.size
      })
    }) else {
      raise InvalidField("deleted dataset storage overlaps recorded free space")
    }
  }
  for section in released {
    raw.release(section.address, section.size)
  }
  Some({ raw, changed: true, })
}

///|
/// Collects raw payload extents owned by datasets that were reachable in
/// `self` but are no longer reachable from `final_file`. The same conservative
/// guards used for single-dataset deletion apply: reachable references, live
/// variable-length datasets, virtual layouts and unknown traversal block raw
/// reclamation. A live dataset must not overlap a released extent.
fn Hdf5File::unreachable_deleted_raw_sections(
  self : Hdf5File,
  final_file : Hdf5File,
  old_addresses : Array[UInt64],
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let info = match final_file.file_space_info() {
    Some(info) if supports_persisted_raw_space(info) => info
    _ => return []
  }
  let live_addresses = final_file.reachable_object_addresses()
  let dead_addresses : Array[UInt64] = []
  for address in old_addresses {
    if !live_addresses.contains(address) {
      dead_addresses.push(address)
    }
  }
  if dead_addresses.is_empty() {
    return []
  }
  let paths = ["/"]
  for node in final_file.walk() {
    if node.kind == Unknown {
      return []
    }
    if !paths.contains(node.path) {
      paths.push(node.path)
    }
    if node.kind == Dataset {
      let metadata = read_dataset_metadata(
        final_file.object_header_at(node.address),
        final_file.superblock.offset_size,
        final_file.superblock.length_size,
      )
      if datatype_contains_reference(metadata.datatype) ||
        datatype_contains_vlen(metadata.datatype) ||
        metadata.layout.kind() == Virtual {
        return []
      }
    }
  }
  for path in paths {
    for attribute in final_file.attributes(path) {
      if datatype_contains_reference(attribute.datatype) {
        return []
      }
    }
  }
  let released : Array[Hdf5FreeSection] = []
  for address in dead_addresses {
    let header = self.object_header_at(address)
    if object_kind(header) != Dataset {
      continue
    }
    let metadata = read_dataset_metadata(
      header,
      self.superblock.offset_size,
      self.superblock.length_size,
    )
    if datatype_contains_reference(metadata.datatype) {
      return []
    }
    metadata_add_regions(released, self.deletion_raw_sections(header, metadata))
  }
  if released.is_empty() {
    return []
  }
  space_validate_regions(released)
  for node in final_file.walk() {
    if node.kind != Dataset {
      continue
    }
    let live_header = final_file.object_header_at(node.address)
    let live_metadata = read_dataset_metadata(
      live_header,
      final_file.superblock.offset_size,
      final_file.superblock.length_size,
    )
    let live = final_file.deletion_raw_sections(live_header, live_metadata)
    guard !released.any(section => {
      live.any(region => {
        section.address < region.address + region.size &&
        region.address < section.address + section.size
      })
    }) else {
      raise InvalidField("deleted subtree storage overlaps another dataset")
    }
  }
  let raw = final_file.raw_space_state(info)
  for section in released {
    guard section.size <= 0x7FFFFFFFUL else {
      raise InvalidField("deleted subtree storage is too large")
    }
    self.space_read(section.address, section.size.to_int()) |> ignore
    guard !raw.all_managers.any(manager => {
      manager.sections.any(free => {
        section.address < free.address + free.size &&
        free.address < section.address + section.size
      })
    }) else {
      raise InvalidField("deleted subtree storage overlaps recorded free space")
    }
  }
  released
}

///|
/// Commits raw-data releases through the persistent raw-space manager.
fn Hdf5File::commit_raw_release_bytes(
  self : Hdf5File,
  regions : Array[Hdf5FreeSection],
) -> Bytes raise Hdf5Error {
  if regions.is_empty() {
    return self.bytes
  }
  let info = match self.file_space_info() {
    Some(info) if supports_persisted_raw_space(info) => info
    _ => return self.bytes
  }
  let raw = self.raw_space_state(info)
  self.validate_metadata_release(regions, raw)
  for region in regions {
    raw.release(region.address, region.size)
  }
  let output = self.bytes.to_fixedarray()
  let tail = @buffer.Buffer::Buffer()
  self.commit_raw_space_state(raw, output, tail)
  self.finish_appended_image(output, tail)
}
