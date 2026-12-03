#!/usr/bin/env bash
set -o errexit -o nounset -o pipefail

readonly source_revision=ec5d85a3d709e5ed138a1668ebfefd366c05ca1e
readonly source_dir=/tmp/gpustack-hami-core
readonly assets=/gpustack-slice-assets

git init -q "$source_dir"
git -C "$source_dir" fetch --depth=1 https://github.com/Project-HAMi/HAMi-core.git "$source_revision"
git -C "$source_dir" checkout --detach "$source_revision"
install -m 0644 "$assets/docker-slice-hostpid.h" "$source_dir/src/include/"
git -C "$source_dir" apply --check "$assets/docker-slice-hami.patch"
git -C "$source_dir" apply "$assets/docker-slice-hami.patch"

mkdir -p /out
gcc -O2 -Wall -Wextra -Werror -DGPUSTACK_HOSTPID_TEST \
    "$assets/docker-slice-hostpid.c" -o /tmp/gpustack-hostpid-test
/tmp/gpustack-hostpid-test
cd "$source_dir"
bash build.sh
install -m 0644 build/libvgpu.so /out/libvgpu.so
install -m 0644 LICENSE /out/HAMi-core-LICENSE
