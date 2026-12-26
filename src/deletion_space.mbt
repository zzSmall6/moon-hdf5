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
fn metadata_add_reference_target(
  targets : Array[UInt64],
  address : UInt64,
  offset_size : Int32,
) -> Unit {
  if address != 0UL &&
    address != heap_undefined_address(offset_size) &&
    !targets.contains(address) {
    targets.push(address)
  }
}

///|
fn Hdf5File::collect_reference_target_value(
  self : Hdf5File,
  datatype : Datatype,
  payload : Bytes,
  offset : Int32,
  targets : Array[UInt64],
) -> Unit raise Hdf5Error {
  let offset_size = self.superblock.offset_size
  let reference = Reader::at(payload, offset).read_bytes(datatype.size)
  if reference_is_null(reference) {
    return
  }
  if datatype.version >= 4 {
    guard datatype.size == offset_size + 10 else {
      raise UnsupportedFeature("version-4 reference has the wrong size")
    }
    let (kind, flags, reader) = version4_reference_header(reference)
    guard kind >= 2 && kind <= 4 else {
      raise UnsupportedFeature("unsupported version-4 reference kind")
    }
    if kind == 2 {
      if (flags & 1) != 0 {
        return
      }
      let token_size = reader.read_u8().to_int()
      guard token_size == offset_size else {
        raise UnsupportedFeature(
          "version-4 reference token size does not match the file address size",
        )
      }
      metadata_add_reference_target(
        targets,
        reader.read_uint_le(token_size),
        offset_size,
      )
    } else {
      let body = self.version4_reference_body(kind, flags, reader)
      if body.external_file is Some(_) {
        return
      }
      guard body.token_size == offset_size else {
        raise UnsupportedFeature(
          "version-4 reference token size does not match the file address size",
        )
      }
      metadata_add_reference_target(targets, body.token_address, offset_size)
    }
    return
  }
  match datatype.reference_kind {
    0 => {
      guard datatype.size == offset_size else {
        raise UnsupportedFeature("legacy object reference has the wrong size")
      }
      metadata_add_reference_target(
        targets,
        Reader::new(reference).read_uint_le(offset_size),
        offset_size,
      )
    }
    1 => {
      guard datatype.size == offset_size + 4 else {
        raise UnsupportedFeature("legacy region reference has the wrong size")
      }
      let reader = Reader::new(reference)
      let heap_address = reader.read_uint_le(offset_size)
      let object_index = reader.read_u32_le()
      guard heap_address != 0UL &&
        heap_address != heap_undefined_address(offset_size) &&
        object_index > 0U &&
        object_index <= 0xFFFFU else {
        raise InvalidField("invalid region-reference heap identifier")
      }
      let object = self.read_reference_heap_object(
        heap_address,
        object_index.reinterpret_as_int(),
      )
      guard object.length() >= offset_size else {
        raise InvalidField("region-reference heap object is too short")
      }
      metadata_add_reference_target(
        targets,
        Reader::new(object).read_uint_le(offset_size),
        offset_size,
      )
    }
    _ => raise UnsupportedFeature("unsupported reference datatype")
  }
}

///|
fn Hdf5File::collect_value_reference_targets(
  self : Hdf5File,
  datatype : Datatype,
  payload : Bytes,
  offset : Int32,
  targets : Array[UInt64],
  depth : Int32,
) -> Unit raise Hdf5Error {
  guard depth < 16 else {
    raise UnsupportedFeature("nested reference value is too deep")
  }
  guard offset >= 0 &&
    datatype.size >= 0 &&
    offset.to_int64() + datatype.size.to_int64() <= payload.length().to_int64() else {
    raise InvalidField("reference value lies outside its payload")
  }
  match datatype.class {
    6 =>
      for compound_member in datatype.compound_members {
        self.collect_value_reference_targets(
          compound_member.datatype,
          payload,
          offset + compound_member.offset,
          targets,
          depth,
        )
      }
    7 => self.collect_reference_target_value(datatype, payload, offset, targets)
    9 =>
      if datatype.base_types.length() == 1 {
        let count = read_uint_at(payload, offset, 4, true)
        if count > 0UL {
          guard count <= 0x7FFFFFFFUL else {
            raise InvalidField("variable-length reference value is too large")
          }
          let base = datatype.base_types[0]
          if datatype_contains_vlen(base) || datatype_contains_reference(base) {
            guard base.size > 0 else {
              raise InvalidField("variable-length base type has zero size")
            }
            let offset_size = self.superblock.offset_size
            let heap_address = read_uint_at(
              payload,
              offset + 4,
              offset_size,
              true,
            )
            let object_index = read_uint_at(
              payload,
              offset + 4 + offset_size,
              4,
              true,
            )
            guard object_index <= 0x7FFFFFFFUL else {
              raise InvalidField("global heap object index is too large")
            }
            let object = self.read_reference_heap_object(
              heap_address,
              object_index.to_int(),
            )
            for index in 0..<count.to_int() {
              self.collect_value_reference_targets(
                base,
                object,
                index * base.size,
                targets,
                depth + 1,
              )
            }
          }
        }
      }
    10 =>
      if datatype.base_types.length() == 1 {
        let base = datatype.base_types[0]
        let mut count = 1L
        for dimension in datatype.array_dimensions {
          guard dimension <= 0x7FFFFFFFUL &&
            count <= 0x7FFFFFFFL / dimension.reinterpret_as_int64() else {
            raise InvalidField("array datatype element count is too large")
          }
          count = count * dimension.reinterpret_as_int64()
        }
        guard base.size > 0 else {
          raise InvalidField("array base type has zero size")
        }
        for index in 0..<count.to_int() {
          self.collect_value_reference_targets(
            base,
            payload,
            offset + index * base.size,
            targets,
            depth + 1,
          )
        }
      }
    _ => ()
  }
}

///|
/// Collects same-file object addresses used by reference values, fills and
/// attributes of every reachable object. External references do not protect
/// local storage.
fn Hdf5File::reachable_reference_targets(
  self : Hdf5File,
) -> Array[UInt64] raise Hdf5Error {
  let targets : Array[UInt64] = []
  for address in self.reachable_object_addresses() {
    let header = self.object_header_at(address)
    if object_kind(header) == Dataset {
      let metadata = read_dataset_metadata(
        header,
        self.superblock.offset_size,
        self.superblock.length_size,
      )
      if datatype_contains_reference(metadata.datatype) {
        let visit = fn(
          payload : Bytes,
          offset : Int32,
        ) -> Unit raise Hdf5Error {
          self.collect_value_reference_targets(
            metadata.datatype,
            payload,
            offset,
            targets,
            0,
          )
        }
        if !self.stream_chunked_dataset_elements(header, metadata, visit) {
          let payload = read_dataset_payload(
            self.bytes,
            header,
            metadata,
            self.superblock.offset_size,
            self.superblock.length_size,
            self.superblock.base_address,
            custom_filters=self.custom_filters,
          )
          let count = metadata.dataspace.element_count()
          guard count >= 0L && count <= 0x7FFFFFFFL else {
            raise InvalidField("dataset element count is too large")
          }
          for index in 0..<count.to_int() {
            self.collect_value_reference_targets(
              metadata.datatype,
              payload,
              index * metadata.datatype.size,
              targets,
              0,
            )
          }
        }
        let (_enabled, fill) = dataset_fill_value_info(
          header,
          metadata.datatype,
        )
        if fill.length() > 0 {
          self.collect_value_reference_targets(
            metadata.datatype,
            fill,
            0,
            targets,
            0,
          )
        }
      }
    }
    for attribute in self.editable_attributes(header) {
      let fields = parse_attribute_fields(
        attribute.data,
        b'\x00',
        self.superblock.length_size,
        shared_messages=Some(self.shared_messages),
      )
      if !datatype_contains_reference(fields.datatype) {
        continue
      }
      let count = fields.dataspace.element_count()
      guard count >= 0L && count <= 0x7FFFFFFFL else {
        raise InvalidField("attribute element count is too large")
      }
      for index in 0..<count.to_int() {
        self.collect_value_reference_targets(
          fields.datatype,
          fields.value_data,
          index * fields.datatype.size,
          targets,
          0,
        )
      }
    }
  }
  targets
}

///|
fn Hdf5File::deletion_raw_sections(
  self : Hdf5File,
  header : ObjectHeader,
  metadata : DatasetMetadata,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  if header.first(msg_external_data_files) is Some(_) {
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
  let mut has_references = false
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
        has_references = true
      }
    }
    let node = self.resolve(path)
    if node.kind == Dataset {
      let other_header = self.object_header_at(node.address)
      let other = self.read_dataset_metadata(path)
      if datatype_contains_reference(other.datatype) {
        has_references = true
      }
      if node.address != target.address {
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
  if has_references {
    let targets = self.reachable_reference_targets() catch { _ => return None }
    if targets.contains(target.address) {
      return None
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
/// `self` but are no longer reachable from `final_file`. Surviving same-file
/// references protect only the datasets they target; unrelated variable-length,
/// reference and virtual objects no longer block reclamation. Unknown traversal
/// and unreadable live references retain the conservative fallback. A live
/// dataset must not overlap a released extent.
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
  let mut has_references = false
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
      if datatype_contains_reference(metadata.datatype) {
        has_references = true
      }
    }
  }
  for path in paths {
    for attribute in final_file.attributes(path) {
      if datatype_contains_reference(attribute.datatype) {
        has_references = true
      }
    }
  }
  let referenced_targets = if has_references {
    final_file.reachable_reference_targets() catch {
      _ => return []
    }
  } else {
    []
  }
  let released : Array[Hdf5FreeSection] = []
  for address in dead_addresses {
    if referenced_targets.contains(address) {
      continue
    }
    let header = self.object_header_at(address)
    if object_kind(header) != Dataset {
      continue
    }
    let metadata = read_dataset_metadata(
      header,
      self.superblock.offset_size,
      self.superblock.length_size,
    )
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
