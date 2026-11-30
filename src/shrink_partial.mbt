///|
fn Hdf5File::sanitize_partial_shrink(
  self : Hdf5File,
  header : ObjectHeader,
  metadata : DatasetMetadata,
  dimensions : Array[UInt64],
) -> Bytes raise Hdf5Error {
  let mut shrinking = false
  let mut partial = false
  for axis in 0..<dimensions.length() {
    if dimensions[axis] < metadata.dataspace.dimensions[axis] {
      shrinking = true
      if dimensions[axis] % metadata.layout.chunk_dimensions[axis].to_uint64() !=
        0UL {
        partial = true
      }
    }
  }
  if !shrinking {
    return self.bytes
  }
  guard !datatype_contains_vlen(metadata.datatype) &&
    !datatype_contains_reference(metadata.datatype) else {
    raise UnsupportedFeature(
      "shrinking heap-backed or reference datatypes is not supported",
    )
  }
  if !partial {
    return self.bytes
  }
  if metadata.dataspace.element_count() == 0L {
    return self.bytes
  }
  let filters = match header.first(msg_filter_pipeline) {
    Some(message) => parse_filters(message, custom_filters=self.custom_filters)
    None => []
  }
  let fill = effective_fill_element(header, metadata.datatype)
  let payload = read_chunked_with_filters(
    self.bytes,
    metadata.layout,
    metadata.dataspace,
    metadata.datatype,
    self.superblock.offset_size,
    self.superblock.base_address,
    fill,
    filters,
    self.superblock.length_size,
  ).to_fixedarray()
  let count = metadata.dataspace.element_count()
  for linear in 0..<count.to_int() {
    let mut remaining = linear.to_uint64()
    let mut outside = false
    let mut axis = dimensions.length()
    while axis > 0 {
      axis = axis - 1
      let coordinate = remaining % metadata.dataspace.dimensions[axis]
      remaining = remaining / metadata.dataspace.dimensions[axis]
      if coordinate >= dimensions[axis] {
        outside = true
      }
    }
    if outside {
      payload.blit_from_bytes(
        linear * metadata.datatype.size,
        fill,
        0,
        fill.length(),
      )
    }
  }
  self.patch_chunked_dataset_data(
    header,
    metadata,
    payload.unsafe_reinterpret_as_bytes(),
    StructuredValues(metadata.datatype, []),
    b"",
  )
}
