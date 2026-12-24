#!/bin/bash
# Downloads the published software of the competing methods at fixed versions.
# usage: get_published_code.sh folder      then: export PUBLISHED_CODE=folder
set -e; mkdir -p "$1"; cd "$1"
get(){ [ -d "$2" ] || git clone -q "https://github.com/$1" "$2"; git -C "$2" checkout -q "$3"; echo "$2 $3"; }
get dpeerlab/WassersteinWormhole WassersteinWormhole cb1e7fb885f985682a34ef6337a45d35cf66db05
get ilyaraz/ot_estimators ot_estimators 1423949de6886b3ab6e17da060c68bf3a76cff92
get oist/treeOT treeOT 56399fb7fc4537abcd3676ebcdf001c13250dc72
get KrishnaswamyLab/DiffusionEMD DiffusionEMD 26f147ca49f87e74587f44565081753a354d46ec
# ot_estimators is C++ and needs Eigen 3.4: build its Python module in ot_estimators/python (see its README), with -I<eigen>
