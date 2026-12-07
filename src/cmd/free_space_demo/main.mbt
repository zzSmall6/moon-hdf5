///|
fn main {
  let args = @env.args()
  try {
    if args.length() == 4 && args[1] == "create-file-space" {
      let writer = @lib.Hdf5Writer::new()
      if args[2] == "paged-draw" {
        writer.set_file_space_page_size(65536)
        writer.set_file_space_reserve(8192)
      } else if args[2] == "paged-large" {
        writer.set_file_space_page_size(4096)
        writer.set_file_space_reserve(16384)
      } else if args[2] == "paged-settings" {
        writer.set_file_space_page_size(8192)
      } else if args[2] == "paged-userblock" {
        writer.set_file_space_page_size(4096)
        writer.set_file_space_reserve(8192)
        writer.set_user_block_content(b"paged-space")
      } else {
        abort("unknown file-space mode: " + args[2])
      }
      writer.add_dataset(
        "/values",
        [8UL],
        Int32Values([10, 11, 12, 13, 14, 15, 16, 17]),
      )
      writer.add_chunked_dataset(
        "/chunks",
        [4UL],
        [2U],
        Int32Values([1, 2, 3, 4]),
        filters=[Deflate(4)],
      )
      @fs.write_bytes_to_file(args[3], writer.encode())
      return
    }
    if args.length() == 4 && args[1] == "create-sequences" {
      let writer = @lib.Hdf5Writer::new()
      if args[2] == "reserve" {
        writer.set_file_space_reserve(16384)
      }
      let datatype = @lib.Datatype::write_vlen_sequence(
        @lib.Datatype::write_integer(true, 4),
      )
      let values : Array[@lib.DatasetValue] = Array::makei(16, index => {
        if args[2] == "duplicates" {
          Sequence([SignedInteger(99L), SignedInteger(100L)])
        } else if index % 3 == 0 {
          Sequence([])
        } else {
          Sequence([SignedInteger(index.to_int64()), SignedInteger(-1L)])
        }
      })
      writer.add_dataset(
        "/keep",
        [1UL],
        StructuredValues(datatype, [
          Sequence([SignedInteger(99L), SignedInteger(100L)]),
        ]),
      )
      writer.add_extensible_dataset(
        "/data",
        [4UL, 4UL],
        [None, None],
        [2U, 2U],
        StructuredValues(datatype, values),
        fill_value=StructuredValues(datatype, [
          Sequence([SignedInteger(99L), SignedInteger(100L)]),
        ]),
        filters=[Shuffle, Deflate(4)],
      )
      @fs.write_bytes_to_file(args[3], writer.encode())
      return
    }
    if args.length() == 4 && args[1] == "create-strings" {
      let writer = @lib.Hdf5Writer::new()
      if args[2] == "reserve" {
        writer.set_file_space_reserve(16384)
      }
      writer.add_extensible_dataset(
        "/data",
        [4UL, 4UL],
        [None, None],
        [2U, 2U],
        VariableStringValues(
          Array::makei(16, index => {
            if args[2] == "duplicates" {
              "缺省"
            } else if index % 3 == 0 {
              ""
            } else {
              "值-" + index.to_string()
            }
          }),
        ),
        fill_value=VariableStringValues(["缺省"]),
        filters=[Shuffle, Deflate(4)],
      )
      @fs.write_bytes_to_file(args[3], writer.encode())
      return
    }
    if args.length() == 6 && args[1] == "resize" {
      let file = @lib.Hdf5File::parse(@fs.read_file_to_bytes(args[2]))
      let shape = if args[4] == "small" {
        [2UL, 4UL]
      } else if args[4] == "empty" {
        [0UL, 4UL]
      } else if args[4] == "partial" {
        [3UL, 3UL]
      } else if args[4] == "mixed" {
        [3UL, 6UL]
      } else if args[4] == "sparse-partial" {
        [999999999UL, 3UL]
      } else if args[4] == "sparse-large" {
        [1000000000UL, 4UL]
      } else if args[4] == "paged-small" {
        [131072UL]
      } else if args[4] == "paged-large" {
        [200000UL]
      } else if args[4] == "swizzled-small" {
        [4UL, 2UL]
      } else if args[4] == "implicit-small" {
        [3UL, 4UL]
      } else if args[4] == "implicit-full" {
        [4UL, 6UL]
      } else if args[4] == "implicit-append" {
        [6UL, 9UL]
      } else if args[4] == "implicit-zero-grow" {
        [2UL, 3UL]
      } else {
        [4UL, 4UL]
      }
      @fs.write_bytes_to_file(args[5], file.resize_dataset(args[3], shape))
      return
    }
    if args.length() == 4 && args[1] == "append-fixed" {
      let file = @lib.Hdf5File::parse(@fs.read_file_to_bytes(args[2]))
      let appended = file.append_dataset(
        "/resizable",
        [2UL, 2UL],
        Int32Values([100, 101, 102, 103]),
      )
      @fs.write_bytes_to_file(args[3], appended)
      return
    }
    if args.length() == 4 && args[1] == "append-single" {
      let file = @lib.Hdf5File::parse(@fs.read_file_to_bytes(args[2]))
      let appended = file.append_dataset(
        "/data",
        [2UL, 4UL],
        Int32Values([100, 101, 102, 103, 104, 105, 106, 107]),
      )
      @fs.write_bytes_to_file(args[3], appended)
      return
    }
    if args.length() == 4 && args[1] == "append-implicit" {
      let file = @lib.Hdf5File::parse(@fs.read_file_to_bytes(args[2]))
      let appended = file.append_dataset(
        "/implicit/extendible",
        [2UL, 3UL],
        Int32Values([100, 101, 102, 103, 104, 105]),
      )
      @fs.write_bytes_to_file(args[3], appended)
      return
    }
    if args.length() == 4 && args[1] == "create-chunks" {
      let writer = @lib.Hdf5Writer::new()
      writer.add_group("/edits")
      writer.set_file_space_reserve(1048576)
      if args[2] == "userblock" {
        writer.set_user_block_content(b"chunk-reserve")
      }
      let values = Array::make(1200, 0)
      for index in 0..<values.length() {
        values[index] = index - 600
      }
      for filtered in [false, true] {
        let suffix = if filtered { "filtered" } else { "raw" }
        let filters : Array[@lib.Hdf5WriteFilter] = if filtered {
          [Shuffle, Deflate(4), Fletcher32]
        } else {
          []
        }
        writer.add_chunked_dataset(
          "/single_" + suffix,
          [30UL, 40UL],
          [30U, 40U],
          Int32Values(values),
          filters~,
        )
        writer.add_chunked_dataset(
          "/fixed_" + suffix,
          [30UL, 40UL],
          [3U, 4U],
          Int32Values(values),
          filters~,
        )
        writer.add_extensible_dataset(
          "/array_" + suffix,
          [30UL, 40UL],
          [None, Some(40UL)],
          [3U, 4U],
          Int32Values(values),
          filters~,
        )
        writer.add_extensible_dataset(
          "/tree_" + suffix,
          [30UL, 40UL],
          [None, None],
          [3U, 4U],
          Int32Values(values),
          filters~,
        )
        if filtered {
          writer.set_chunk_filter_mask("/fixed_" + suffix, 0, 7U)
        }
      }
      writer.add_chunked_dataset(
        "/names",
        [5UL],
        [2U],
        VariableStringValues(["alpha", "月亮", "", "beta", "alpha"]),
        filters=[Deflate(4)],
      )
      @fs.write_bytes_to_file(args[3], writer.encode())
      return
    }
    if args.length() == 4 && args[1] == "create" {
      let writer = @lib.Hdf5Writer::new()
      writer.set_file_space_reserve(8192)
      if args[2] == "userblock" {
        writer.set_user_block_content(b"reserved-space")
      }
      writer.add_dataset(
        "/target",
        [512UL],
        Int32Values(Array::make(512, 42)),
        fill_value=Int32Values([-1]),
      )
      writer.add_dataset(
        "/second",
        [512UL],
        Int32Values(Array::make(512, 7)),
        fill_value=Int32Values([-1]),
      )
      writer.add_chunked_dataset(
        "/chunks",
        [4UL],
        [2U],
        Int32Values([1, 2, 3, 4]),
        filters=[Shuffle, Deflate(4)],
      )
      writer.add_attribute(
        "/target",
        "unit",
        [],
        FixedStringValues(["items"], 8),
      )
      writer.add_attribute(
        "/second",
        "unit",
        [],
        FixedStringValues(["items"], 8),
      )
      writer.add_attribute(
        "/chunks",
        "unit",
        [],
        FixedStringValues(["items"], 8),
      )
      @fs.write_bytes_to_file(args[3], writer.encode())
      return
    }
    if args.length() == 5 && args[1] == "delete" {
      let file = @lib.Hdf5File::parse(@fs.read_file_to_bytes(args[2]))
      @fs.write_bytes_to_file(args[4], file.delete_object(args[3]))
      return
    }
    if args.length() == 5 &&
      (args[1] == "relocate" || args[1] == "patch" || args[1] == "patch-noise") {
      let file = @lib.Hdf5File::parse(@fs.read_file_to_bytes(args[2]))
      let output = if args[1] == "relocate" {
        file.relocate_dataset_storage(args[3])
      } else {
        let count = file.read_dataset_metadata(args[3]).dataspace.element_count()
        let mut state = 123456789U
        let values = Array::makei(count.to_int(), _index => {
          if args[1] == "patch-noise" {
            state = state ^ (state << 13)
            state = state ^ (state >> 17)
            state = state ^ (state << 5)
            state.reinterpret_as_int()
          } else {
            42
          }
        })
        file.patch_dataset_values(args[3], Int32Values(values))
      }
      @fs.write_bytes_to_file(args[4], output)
      return
    }
    for index in 1..<args.length() {
      let file = @lib.Hdf5File::parse(@fs.read_file_to_bytes(args[index]))
      let managers = file.free_space_managers()
      let mut total = 0UL
      for manager in managers {
        total = total + manager.total_space
      }
      println("file " + args[index] + " " + total.to_string())
      for manager in managers {
        for section in manager.sections {
          println(section.address.to_string() + " " + section.size.to_string())
        }
      }
    }
  } catch {
    error => {
      eprintln(error.to_string())
      @sys.exit(1)
    }
  }
}
