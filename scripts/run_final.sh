#!/bin/bash
#final runs, all L0, 10 epochs, penalty 0.06, seeds 0-2
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${OUT:-runs/final}
PEN="aux_norm=0.06"

run(){ $PY training.py --out-dir $OUT "$@"; }

#model config rank lr
arms(){
    local c=configs/$1/pets.yaml r=$2 lr=$3
    for s in 0 1 2; do
        run --config $c --variant baseline --rank $r --seed $s --set epochs=10 lr.0=$lr $PEN
        run --config $c --variant baseline --rank $r --seed $s --set epochs=10 lr.0=$lr $PEN slot=true
        run --config $c --variant diff --rank $r --seed $s --set epochs=10 lr.0=$lr $PEN
    done
    run --config $c --variant baseline --seed 0 --set epochs=10
}

#no penalty controls: lora, plus slot and/or full copy diff
nopen(){
    local c=configs/$1/pets.yaml r=$2 lr=$3
    for s in 0 1 2; do
        run --config $c --variant baseline --rank $r --seed $s --set epochs=10 lr.0=$lr
        for x in "${@:4}"; do
            if [ $x == slot ]; then run --config $c --variant baseline --rank $r --seed $s --set epochs=10 lr.0=$lr slot=true; fi
            if [ $x == full ]; then run --config $c --variant diff --seed $s --set epochs=10 lr.0=$lr; fi
        done
    done
}

#many to one with the fixed +1 (b stays 0)
fixed(){
    for s in 0 1 2; do
        run --config configs/$1/pets.yaml --variant baseline --rank $2 --seed $s --set epochs=10 lr.0=$3 $PEN slot_fixed=true
    done
}

#v2 style per token lambda
v2(){
    for s in 0 1 2; do
        run --config configs/$1/pets.yaml --variant diff --rank $2 --seed $s --set epochs=10 lr.0=$3 $PEN lam_tok=true
    done
}

#per token null logit (b + w^T x_i), with the penalty and optionally without
tok(){
    for s in 0 1 2; do
        run --config configs/$1/pets.yaml --variant baseline --rank $2 --seed $s --set epochs=10 lr.0=$3 $PEN slot_tok=true
        if [ "$4" == nopen ]; then run --config configs/$1/pets.yaml --variant baseline --rank $2 --seed $s --set epochs=10 lr.0=$3 slot_tok=true; fi
    done
}

arms augreg_s 32 1e-3
nopen augreg_s 32 1e-3 slot full
arms augreg_b 32 1e-3
nopen augreg_b 32 1e-3
arms dinov2_l 64 3e-4
nopen dinov2_l 64 3e-4 slot full
arms augreg_l 64 3e-4
arms clip_l 64 3e-4
v2 augreg_s 32 1e-3
v2 dinov2_l 64 3e-4
fixed augreg_s 32 1e-3
fixed augreg_b 32 1e-3
fixed dinov2_l 64 3e-4
fixed augreg_l 64 3e-4
fixed clip_l 64 3e-4
tok augreg_s 32 1e-3 nopen
tok augreg_b 32 1e-3
tok dinov2_l 64 3e-4 nopen
tok augreg_l 64 3e-4
tok clip_l 64 3e-4

#cifar-100, small model only
for s in 0 1 2; do
    c=configs/augreg_s/cifar100.yaml
    run --config $c --variant baseline --rank 32 --seed $s --set epochs=10 $PEN
    run --config $c --variant baseline --rank 32 --seed $s --set epochs=10 $PEN slot=true
    run --config $c --variant diff --rank 32 --seed $s --set epochs=10 $PEN
done