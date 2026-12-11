from contextlib import ExitStack
from itertools import chain
from pathlib import Path

import astropy.units as u
import h5py
import hdf5plugin
import healpy as hp
import numpy as np
from astropy.cosmology import units as cu
from loguru import logger

from diffpipe import BadInputError
from diffpipe.files import FileType
from diffpipe.header import write_opencosmo_header
from diffpipe.index import (
    combine_counts,
    get_counts,
    make_combined_file_map,
    verify_index,
)
from diffpipe.schema import get_columns_in_group, verify_slice_files
from diffpipe.updaters import UPDATERS

COMPRESSION = hdf5plugin.Blosc2(
    cname="lz4", clevel=5, filters=hdf5plugin.Blosc2.BITSHUFFLE
)

LITTLE_H = 0.6766
u.add_enabled_units(cu)

COLUMNS_TO_SKIP = ["ra", "dec"]
COLUMN_RENAMES = {"ra_nfw": "ra", "dec_nfw": "dec"}
UNIT_MAP = {"ra_obs": u.deg, "dec_obs": u.deg}
GAL_ID = "gal_id"

# Column holding each galaxy's id. Inputs may ship with their own ids, which are kept
# as they are. Otherwise diffpipe generates them (see SLICE_ID_SHIFT).
ID_COLUMN = "gal_id"

# A generated gal_id is its slice in the bits above this one, and its row within the
# slice below. Ids are unique across slices without any slice needing the length of
# another, and leave room for 2**40 (~1e12) rows per slice
SLICE_ID_SHIFT = 40

# In-memory output files grow in steps of this size. HDF5's 64 KiB default would
# mean reallocating (and copying) a multi-GB image thousands of times
OUTPUT_BLOCK_SIZE = 64 * 1024**2


def open_input(path: Path, in_memory: bool) -> h5py.File:
    if in_memory:
        # Read the whole file with one sequential read, rather than one small read
        # per chunk and metadata block
        return h5py.File(path, "r", driver="core", backing_store=False)
    return h5py.File(path, "r")


def open_output(path: Path, in_memory: bool) -> h5py.File:
    if in_memory:
        # Build the file in memory, and write it with one sequential write on close.
        # Calling flush() on this file writes out the entire image, so don't.
        return h5py.File(
            path, "w", driver="core", backing_store=True, block_size=OUTPUT_BLOCK_SIZE
        )
    return h5py.File(path, "w")


def process_slice(
    slice,
    step_data,
    index_depth,
    simulation,
    inputs_in_memory=True,
    output_in_memory=True,
):
    logger.info(f"Working on slice {slice}")
    output_path = step_data["output_path"]  # required
    all_slices = step_data["all_slices"]  # required
    id_offset = slice << SLICE_ID_SHIFT
    schema_path = step_data["schema_path"]  # required
    files = {FileType.CORE: step_data[FileType.CORE]}  # required
    if FileType.SYNTH_CORE in step_data:  # optional
        files[FileType.SYNTH_CORE] = step_data[FileType.SYNTH_CORE]

    # The output is written under a temporary name, and renamed once it is complete,
    # so a file with the final name is always a finished output (--restart relies
    # on this).
    partial_path = output_path.with_name(f"{output_path.name}.partial")

    # Each file is opened exactly once, and verified once it is open. The output is
    # closed (and so, when in memory, written out) before the inputs.
    with ExitStack() as stack:
        sources = {
            file_type: [
                stack.enter_context(open_input(p, inputs_in_memory)) for p in paths
            ]
            for file_type, paths in files.items()
        }
        try:
            verify_slice_files(
                slice, list(chain.from_iterable(sources.values())), schema_path
            )
        except BadInputError as e:
            logger.critical(f"Slice {slice}: {e}")
            raise
        target = stack.enter_context(open_output(partial_path, output_in_memory))

        pixels_with_data = write_files(sources, target, index_depth, id_offset)
        z_phot_table = get_z_phot_tables(sources)

        write_opencosmo_header(
            sources[FileType.CORE][0],
            target,
            simulation,
            slice,
            all_slices,
            pixels_with_data,
            index_depth,
            z_phot_table,
        )

    partial_path.replace(output_path)
    logger.success(f"Successfully wrote data for slice {slice}")


def get_z_phot_tables(sources):
    z_range = (np.inf, -np.inf)
    n = 0
    for f in chain.from_iterable(sources.values()):
        z_phot_table = f["metadata"]["z_phot_table"][:]
        if z_phot_table.min() < z_range[0]:
            z_range = (z_phot_table.min(), z_range[1])
        if z_phot_table.max() > z_range[1]:
            z_range = (z_range[0], z_phot_table.max())
        if len(z_phot_table) > n:
            n = len(z_phot_table)

    return np.linspace(*z_range, n)


def write_files(sources, target, max_level, id_offset):
    counts = {}
    file_map = {}
    for file_type, file_type_sources in sources.items():
        counts[file_type] = {f: get_counts(max_level, f) for f in file_type_sources}
        file_map[file_type] = make_combined_file_map(max_level, file_type_sources)

    allocate_file(target, sources, file_map)
    write_single_file(sources, target, file_map, id_offset)
    pixels_with_data = write_indices(target, counts, max_level)
    if FileType.SYNTH_CORE in sources and len(sources) > 1:
        if_group = target.require_group(f"{FileType.SYNTH_CORE.value}/load/if")
        if_group.attrs["synth_cores"] = True

    if len(sources) > 1:
        for group_name, group in target.items():
            if group_name == "header":
                continue
            verify_index(group, max_level)
    else:
        verify_index(target, max_level)
    return pixels_with_data


def write_indices(target, counts, max_level):
    if len(counts) == 1:
        file_type = next(iter(counts.keys()))
        return write_index(target, counts[file_type], max_level)

    pixels_with_data = np.array([], dtype=int)
    for file_type, file_type_counts in counts.items():
        output_group = target[file_type.value]
        file_type_pixels = write_index(output_group, file_type_counts, max_level)
        pixels_with_data = np.union1d(pixels_with_data, file_type_pixels)
    return pixels_with_data


def write_index(output_group, counts, max_level):
    index_group = output_group.require_group("index")
    nside = 2**max_level
    npix = hp.nside2npix(nside)
    starts = np.zeros(npix, dtype=np.int32)
    sizes = np.zeros(npix, dtype=np.int32)
    combined_counts = combine_counts(counts)
    pixels = np.sort(np.fromiter(combined_counts.keys(), dtype=int))
    min_ = pixels[0]
    max_ = pixels[-1]

    running_total = 0

    for pixel in range(min_, max_ + 1):
        pixel_count = combined_counts.get(pixel, 0)
        sizes[pixel] = pixel_count
        starts[pixel] = running_total
        running_total += pixel_count
    starts[max_ + 1 :] = running_total
    pixels_with_data = np.where(sizes > 0)[0]

    for level in range(max_level, -1, -1):
        level_group = index_group.require_group(f"level_{level}")
        level_group.create_dataset("start", data=starts, compression=COMPRESSION)
        level_group.create_dataset("size", data=sizes, compression=COMPRESSION)
        sizes = sizes.reshape(-1, 4).sum(axis=1)
        starts = np.insert(np.cumsum(sizes), 0, 0)[:-1]
    return pixels_with_data


def write_single_file(source_files, file_target, file_map, id_offset):
    if len(source_files) == 1:
        file_type = next(iter(source_files.keys()))
        sources = source_files[file_type]
        known_columns = [
            get_columns_in_group(sf["data"], verify_length=False) for sf in sources
        ]
        for column_name in known_columns[0].keys():
            column_sources = [kc[column_name] for kc in known_columns]
            write_column(
                file_target["data"], column_sources, column_name, file_map[file_type]
            )
        if ID_COLUMN not in known_columns[0]:
            ids = file_target["data"][ID_COLUMN]
            ids[:] = id_offset + np.arange(0, len(ids))

        return

    local_offset = 0
    for file_type, sources in source_files.items():
        known_columns = [
            get_columns_in_group(sf["data"], verify_length=False) for sf in sources
        ]
        dataset_group = file_target[f"{file_type.value}/data"]

        for column_name in known_columns[0].keys():
            column_sources = [kc[column_name] for kc in known_columns]
            write_column(
                dataset_group,
                column_sources,
                column_name,
                file_map[file_type],
            )
        dataset_length = len(dataset_group[ID_COLUMN])
        if ID_COLUMN not in known_columns[0]:
            ids = id_offset + local_offset + np.arange(dataset_length)
            dataset_group[ID_COLUMN][:] = ids

        local_offset += dataset_length


def write_column(output_data_group, sources, column_name, full_map):
    if column_name in UPDATERS:
        data = UPDATERS[column_name](sources, full_map)
    else:
        data = np.concat([source[:] for source in sources])
    attributes = dict(sources[0].attrs)
    if column_name in COLUMNS_TO_SKIP:
        return
    if column_name in UNIT_MAP:
        attributes["unit"] = str(UNIT_MAP[column_name])

    output_column_name = COLUMN_RENAMES.get(column_name, column_name)
    if attributes.get("unit", "") != "":
        unit = u.Unit(attributes["unit"])

        try:
            bases = unit.bases
            index = bases.index(cu.littleh)
            h_power = unit.powers[index]
        except (ValueError, AttributeError):
            h_power = 0

        if h_power != 0:
            data = data * LITTLE_H**h_power
            unit = unit / cu.littleh**h_power
            attributes["unit"] = str(unit)

    output_ds = output_data_group[output_column_name]
    output_ds[:] = data[full_map]
    output_ds.attrs.update(attributes)


def allocate_dataset_group(group, sources, total_length):
    data_group = group.require_group("data")
    shapes = {}
    dtypes = {}
    columns = get_columns_in_group(sources[0]["data"], verify_length=False)
    for colname, col in columns.items():
        shapes[colname] = col.shape[1:]
        dtypes[colname] = col.dtype
    # Ids that ship with the inputs are copied like any other column. Otherwise, make
    # room for generated ones
    if ID_COLUMN not in dtypes:
        dtypes[ID_COLUMN] = np.int64
        shapes[ID_COLUMN] = ()

    for col, dtype in dtypes.items():
        if col in COLUMNS_TO_SKIP:
            continue
        name = COLUMN_RENAMES.get(col, col)
        shape = (total_length,) + shapes[col]

        data_group.create_dataset(
            name, shape=shape, dtype=dtype, compression=COMPRESSION
        )


def allocate_file(f_output, sources, file_map):
    if len(file_map) == 1:
        file_type = next(iter(file_map.keys()))
        allocate_dataset_group(f_output, sources[file_type], len(file_map[file_type]))
    else:
        for file_type, file_type_map in file_map.items():
            group = f_output.require_group(file_type.value)
            allocate_dataset_group(group, sources[file_type], len(file_type_map))
