"""PEP 517 build backend wrapping uv_build with Zopfli ZIP_DEFLATED wheel recompression."""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import uv_build
import zopfli

build_editable = uv_build.build_editable
build_sdist = uv_build.build_sdist
get_requires_for_build_editable = uv_build.get_requires_for_build_editable
get_requires_for_build_sdist = uv_build.get_requires_for_build_sdist
get_requires_for_build_wheel = uv_build.get_requires_for_build_wheel
prepare_metadata_for_build_editable = uv_build.prepare_metadata_for_build_editable
prepare_metadata_for_build_wheel = uv_build.prepare_metadata_for_build_wheel


def build_wheel(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    name = uv_build.build_wheel(wheel_directory, config_settings, metadata_directory)
    wheel_path = Path(wheel_directory) / name
    fd, tmp_name = tempfile.mkstemp(prefix=name + ".", suffix=".tmp", dir=wheel_directory)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with (
            zipfile.ZipFile(wheel_path, "r") as src,
            zopfli.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, iterations=15) as dst,
        ):
            for info in src.infolist():
                out_info = zipfile.ZipInfo(filename=info.filename, date_time=info.date_time)
                out_info.compress_type = info.compress_type
                out_info.external_attr = info.external_attr
                out_info.create_system = info.create_system
                dst.writestr(out_info, src.read(info.filename))
        shutil.copymode(wheel_path, tmp_path)
        tmp_path.replace(wheel_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return name
