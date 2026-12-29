"""Verify SOHM index, location-one target and global heap reclamation."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import h5py
import numpy as np

from hdf5_raw import object_header_messages, uint
from verify_space_reuse import edit, sections


ROOT = Path(__file__).resolve().parents[1]


def superblock_layout(data: bytes) -> tuple[int, int, int]:
    assert data[:8] == b"\x89HDF\r\n\x1a\n"
    assert data[8] in (2, 3)
    offset_size = data[9]
    length_size = data[10]
    base_address = uint(data, 12, offset_size)
    return offset_size, length_size, base_address


def v1_object_header_messages(
    data: bytes,
    address: int,
    offset_size: int,
    length_size: int,
) -> list[tuple[int, int, bytes]]:
    assert data[address] == 1, "expected a v1 object header"
    chunk_size = uint(data, address + 8, 4)
    chunks = [(address + 16, chunk_size)]
    seen: set[int] = set()
    messages: list[tuple[int, int, bytes]] = []
    while chunks:
        start, size = chunks.pop(0)
        assert start not in seen
        seen.add(start)
        cursor = start
        end = start + size
        assert end <= len(data)
        while cursor + 8 <= end:
            message_type = uint(data, cursor, 2)
            message_size = uint(data, cursor + 2, 2)
            message_flags = data[cursor + 4]
            payload_start = cursor + 8
            payload_end = payload_start + message_size
            assert payload_end <= end
            payload = data[payload_start:payload_end]
            if message_type == 0x10:
                continuation_address = uint(payload, 0, offset_size)
                continuation_size = uint(payload, offset_size, length_size)
                chunks.append((continuation_address, continuation_size))
            else:
                messages.append((message_type, message_flags, payload))
            cursor = payload_end
        assert cursor == end
    return messages


def extension_messages(
    data: bytes,
    address: int,
    offset_size: int,
    length_size: int,
) -> list[tuple[int, int, bytes]]:
    if data[address] == 1:
        return v1_object_header_messages(
            data, address, offset_size, length_size
        )
    return object_header_messages(data, address, offset_size, length_size)


def parse_sohm_table(path: Path) -> tuple[list[dict[str, int]], int, int]:
    data = path.read_bytes()
    offset_size, length_size, base_address = superblock_layout(data)
    assert offset_size == 8 and length_size == 8
    extension_address = uint(data, 12 + offset_size, offset_size)
    sohm_messages = [
        payload
        for message_type, _, payload in extension_messages(
            data, extension_address, offset_size, length_size
        )
        if message_type == 0x0F
    ]
    assert len(sohm_messages) == 1, "expected one SOHM table message"
    payload = sohm_messages[0]
    assert payload[0] == 0
    table_address = uint(payload, 1, offset_size)
    index_count = payload[1 + offset_size]
    assert 1 <= index_count <= 8
    table_offset = base_address + table_address
    assert data[table_offset : table_offset + 4] == b"SMTB"
    entries: list[dict[str, int]] = []
    cursor = table_offset + 4
    record_size = 14 + 2 * offset_size
    undefined = (1 << (8 * offset_size)) - 1
    for _ in range(index_count):
        entry_version = data[cursor]
        assert entry_version == 0
        index_address = uint(data, cursor + 14, offset_size)
        heap_address = uint(data, cursor + 14 + offset_size, offset_size)
        entries.append(
            {
                "index_type": data[cursor + 1],
                "message_types": uint(data, cursor + 2, 2),
                "minimum_size": uint(data, cursor + 4, 4),
                "list_max": uint(data, cursor + 8, 2),
                "btree_min": uint(data, cursor + 10, 2),
                "message_count": uint(data, cursor + 12, 2),
                "index_address": index_address,
                "heap_address": heap_address,
            }
        )
        cursor += record_size
    assert cursor + 4 <= len(data)
    return entries, base_address, undefined


def count_width(value: int) -> int:
    if value < 1 << 8:
        return 1
    if value < 1 << 16:
        return 2
    if value < 1 << 32:
        return 4
    return 8


def read_varuint(data: bytes, position: int, width: int) -> tuple[int, int]:
    value = 0
    for index in range(width):
        value |= data[position + index] << (8 * index)
    return value, position + width


def v2_btree_records(
    data: bytes,
    address: int,
    offset_size: int,
    length_size: int,
) -> list[bytes]:
    header = data[address : address + 38]
    assert header[:4] == b"BTHD"
    node_type = header[5]
    node_size = uint(header, 6, 4)
    record_size = uint(header, 10, 2)
    depth = uint(header, 12, 2)
    root = uint(header, 16, offset_size)
    root_count = uint(header, 16 + offset_size, 2)
    assert node_type == 7 and record_size == 17
    capacities = [(node_size - 10) // record_size]
    count_widths = [0]
    total_widths = [0]
    totals = [capacities[0]]
    for level in range(1, depth + 1):
        child_width = count_width(capacities[level - 1])
        total_width = count_width(totals[level - 1]) if level > 1 else 0
        pointer_size = offset_size + child_width + total_width
        capacity = (node_size - 10 - pointer_size) // (record_size + pointer_size)
        capacities.append(capacity)
        count_widths.append(child_width)
        total_widths.append(total_width)
        totals.append(totals[level - 1] * (capacity + 1) + capacity)

    def walk(node_address: int, node_depth: int, count: int, total: int) -> list[bytes]:
        node = data[node_address : node_address + node_size]
        assert len(node) == node_size
        position = 6
        records = []
        for _ in range(count):
            records.append(node[position : position + record_size])
            position += record_size
        children: list[tuple[int, int, int]] = []
        if node_depth > 0:
            child_width = count_widths[node_depth]
            total_width = total_widths[node_depth]
            for _ in range(count + 1):
                child_address = uint(node, position, offset_size)
                position += offset_size
                child_count, position = read_varuint(node, position, child_width)
                if total_width > 0:
                    child_total, position = read_varuint(
                        node, position, total_width
                    )
                else:
                    child_total = child_count
                children.append((child_address, child_count, child_total))
        assert node_depth == 0 or total >= 0
        result: list[bytes] = []
        for index, record in enumerate(records):
            if node_depth > 0:
                child_address, child_count, child_total = children[index]
                result.extend(
                    walk(child_address, node_depth - 1, child_count, child_total)
                )
            result.append(record)
        if node_depth > 0:
            child_address, child_count, child_total = children[count]
            result.extend(
                walk(child_address, node_depth - 1, child_count, child_total)
            )
        return result

    return walk(root, depth, root_count, 0)


def sohm_records(
    path: Path,
    entry: dict[str, int],
    base_address: int,
) -> list[bytes]:
    data = path.read_bytes()
    if entry["message_count"] == 0:
        return []
    index_address = base_address + entry["index_address"]
    if entry["index_type"] == 0:
        assert data[index_address : index_address + 4] == b"SMLI"
        start = index_address + 4
        return [
            data[start + index * 17 : start + (index + 1) * 17]
            for index in range(entry["message_count"])
        ]
    records = v2_btree_records(data, index_address, 8, 8)
    assert len(records) == entry["message_count"]
    return records


def location_one_targets(records: list[bytes], offset_size: int) -> set[int]:
    return {
        uint(record, 9, offset_size)
        for record in records
        if record[0] == 1
    }


def global_heap_addresses(path: Path, base_address: int) -> list[int]:
    data = path.read_bytes()
    result = []
    start = 0
    while True:
        offset = data.find(b"GCOL", start)
        if offset < 0:
            break
        result.append(offset - base_address)
        start = offset + 4
    return result


def covered(regions: list[tuple[int, int]], address: int, size: int = 1) -> bool:
    return any(
        start <= address and address + size <= start + length
        for start, length in regions
    )


def free_regions(path: Path) -> tuple[int, list[tuple[int, int]]]:
    with h5py.File(path, "r") as handle:
        total = handle.id.get_freespace()
        regions = sections(handle)
        assert sum(size for _, size in regions) == total
        return total, regions


def probe_reopen(path: Path, location_one: bool) -> None:
    probe = path.with_name(path.stem + "-probe.h5")
    shutil.copyfile(path, probe)
    with h5py.File(probe, "r+") as handle:
        dataset = handle.create_dataset(
            "probe", data=np.arange(4, dtype="<i4"), track_times=False
        )
        dataset.attrs["probe_vlen"] = "probe-" + "q" * 120
        if location_one:
            handle.create_dataset(
                "probe_unique", shape=(5,), dtype="<f4", track_times=False
            )
    with h5py.File(probe, "r") as handle:
        assert handle["probe"].attrs["probe_vlen"] == "probe-" + "q" * 120
        if location_one:
            assert handle["probe_unique"].shape == (5,)
            assert handle["probe_unique"].dtype == np.dtype("<f4")


def verify() -> None:
    if h5py.version.hdf5_version != "1.14.6":
        raise SystemExit("shared-message reclamation requires HDF5 1.14.6")
    source = ROOT / "testdata/shared_messages_edges.h5"
    initial_entries, base_address, undefined = parse_sohm_table(source)
    assert [entry["message_count"] for entry in initial_entries] == [8, 4, 1, 0, 0]
    assert [entry["index_type"] for entry in initial_entries] == [1, 1, 0, 0, 0]
    initial_records = sohm_records(source, initial_entries[0], base_address)
    with h5py.File(source, "r") as handle:
        unique_address = h5py.h5o.get_info(handle["unique"].id).addr
    assert unique_address in location_one_targets(initial_records, 8)
    global_heaps = global_heap_addresses(source, base_address)
    assert len(global_heaps) == 2
    storage_starts = [
        base_address + entry["index_address"]
        for entry in initial_entries[:3]
    ] + [base_address + entry["heap_address"] for entry in initial_entries[:3]]

    with tempfile.TemporaryDirectory(prefix="moon-hdf5-sohm-") as directory:
        temporary = Path(directory)
        current = source
        expected_counts = [
            [8, 4, 1, 0, 0],
            [8, 4, 1, 0, 0],
            [8, 0, 1, 0, 0],
            [8, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ]
        paths = ["/dead", "/unique", "/keep", "/common0", "/common1"]
        for step, path in enumerate(paths, start=1):
            output = temporary / f"step-{step}.h5"
            edit("delete", current, path, output)
            entries, _, _ = parse_sohm_table(output)
            assert [entry["message_count"] for entry in entries] == expected_counts[step - 1]
            if step >= 3:
                assert entries[1]["index_type"] == 0
                assert entries[1]["index_address"] == undefined
                assert entries[1]["heap_address"] == undefined
            if step == 5:
                for entry in entries:
                    assert entry["message_count"] == 0
                    assert entry["index_type"] == 0
                    assert entry["index_address"] == undefined
                    assert entry["heap_address"] == undefined
            _, regions = free_regions(output)
            if step <= 4:
                assert not covered(regions, unique_address)
                records = sohm_records(output, entries[0], base_address)
                assert unique_address in location_one_targets(records, 8)
                assert entries[2]["message_count"] == 1
                assert entries[2]["index_type"] == 0
                assert entries[2]["index_address"] != undefined
                assert entries[2]["heap_address"] != undefined
                assert not covered(regions, storage_starts[0])
                assert not covered(regions, storage_starts[2])
                assert not covered(regions, storage_starts[3])
                assert not covered(regions, storage_starts[5])
            if step in (1, 2):
                assert not any(covered(regions, address) for address in global_heaps)
                assert all(
                    not covered(regions, address) for address in storage_starts
                )
            if step >= 3:
                assert all(covered(regions, address) for address in global_heaps)
                assert covered(regions, storage_starts[1])
                assert covered(regions, storage_starts[4])
            if step == 5:
                assert covered(regions, unique_address)
                assert all(covered(regions, address) for address in storage_starts)
            with h5py.File(output, "r") as handle:
                if step == 1:
                    assert handle["keep/v0"].attrs["a_live"] == "live-" + "y" * 120
                if step <= 4:
                    np.testing.assert_array_equal(
                        handle["common1" if step < 5 else "common0"][:],
                        np.arange(3, dtype="<i8"),
                    )
                else:
                    assert list(handle.keys()) == []
            probe_reopen(output, location_one=step == 2)
            current = output
    print("Verified SOHM index, location-one target and global heap reclamation")


if __name__ == "__main__":
    verify()
