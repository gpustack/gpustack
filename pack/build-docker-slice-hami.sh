#!/usr/bin/env bash
set -o errexit -o nounset -o pipefail

readonly source_revision=ec5d85a3d709e5ed138a1668ebfefd366c05ca1e
readonly source_sha256=ffc1293fa3432c6123d886ac5a1fa35d8b1a6e3a4819c2a09cfd18df14d8b366
readonly source_dir=/tmp/gpustack-hami-core
readonly assets=/gpustack-slice-assets

git init -q "$source_dir"
git -C "$source_dir" fetch --depth=1 https://github.com/Project-HAMi/HAMi-core.git "$source_revision"
git -C "$source_dir" checkout --detach "$source_revision"
cd "$source_dir"
# Verify the pinned file names and contents before applying our local changes.
git ls-files -z | xargs -0 sha256sum --binary -- > /tmp/gpustack-hami-source.manifest
printf '%s  /tmp/gpustack-hami-source.manifest\n' "$source_sha256" | sha256sum --check -
install -m 0644 "$assets/docker-slice-hostpid.h" "$source_dir/src/include/"
git -C "$source_dir" apply --check "$assets/docker-slice-hami.patch"
git -C "$source_dir" apply "$assets/docker-slice-hami.patch"

mkdir -p /out
gcc -O2 -Wall -Wextra -Werror -DGPUSTACK_HOSTPID_TEST \
    "$assets/docker-slice-hostpid.c" -o /tmp/gpustack-hostpid-test
/tmp/gpustack-hostpid-test
bash build.sh
install -m 0644 build/libvgpu.so /out/libvgpu.so
install -m 0644 LICENSE /out/HAMi-core-LICENSE
