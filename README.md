# DeepeeRT - A "Basics-only" Ray Tracing Library for Double-Precision Ray Tracing

Build Status:
[![Windows](https://github.com/NVIDIA/deepeeRT/actions/workflows/Windows.yml/badge.svg)](https://github.com/NVIDIA/deepeeRT/actions/workflows/Windows.yml) 
[![Ubuntu](https://github.com/NVIDIA/deepeeRT/actions/workflows/Ubuntu.yml/badge.svg)](https://github.com/NVIDIA/deepeeRT/actions/workflows/Ubuntu.yml)

## Introduction

The goal of this library/project is to allow scientists and other
practitioners to perform ray tracing computations in double precision,
i.e., where both rays, hits, and geometry can be specified in FP64
precision, and traversal and intersection happen in FP64 precision as
well.

Wherever possible we encourage users to use single precision based
(and more complete!) tools such as OptiX; but for those that for some
reason cannot rely on use single precision calculations this library
offers a simple, "OptiX Prime" like API for specifying (double
precision) triangle mesh geometry and single instance layer worlds,
and to trace arrays of rays to get arrays of hits. 

Unlike more complete libraries such as OptiX this library will
explicitly *not* contain a full implementation of the RTX Pipeline
(ie, no AnyHit, ClosestHit, Intersection, etc programs, no ray types,
ray payloads, shader binding tables, etc), nor features such as ray
reordering, denoising, etc. Instead, this library intentionally
focusses on only tracing rays, reading rays from a device-array of
rays, and filling in a corresponding device array of hits.

## Changes in 1.x

When initially conceived the naming scheme used in this library
generally built on the abbreviation of "DPRT" for "Double Precision
Ray Tracing", and on the way that DP is generally pronouced as "dee
pee". However, it used this general idea in many different and
inconstent ways---API types and functions started with
`dpr<Function>()` and `DPR<Type>` (some actually used `DP<Type>`...),
constants with `DPR_`; namespace was `dprt::`; main subdir name was
`dp/`; repo name, library name, and install dir name was `deepeeRT`;
some C and CMake constants used `DEEPEERT` and some `DEEPEE`; etc.

For 1.0, this has undergone a significant cleanup: The repo name
cannot easily be changed, but pretty much everything else has changed
to 'dprt': install directory is now `dprt/`, as is the main source
dir; install target name is now also `dprt`, so apps should now use
`find_package(dprt)` and link to `dprt::dprt`. Installed header file
is `dprt/dprt.h`.. Finally, API names are now:
for types `DPRT<Type>`, for functions `dprt<Function>()`,
and for all constants and enums `DPRT_<constant>`.

For 1.0 we also renamed the `world` to be a `model` (to become more
consistent with other graphics APIs); we have also deprecated the
`_DP` vs `_SP` suffix naming scheme that was used for showing which
functions used double vs single precision arguments (`dprt` only uses
doubles, anyway).

## Tracing with Material Tracking (`dprtTrace_OpenMC()`)

In addition to the regular `dprtTrace()`, which reports the closest
hit along each ray, `dprtTrace_OpenMC()` traces rays the way a
particle-transport code such as OpenMC (with DAGMC geometry) needs
them: each ray knows which material it currently travels in, and each
triangle mesh knows which materials are on its two sides. A ray then
reports the closest surface where it actually *changes material*, and
ignores all other surfaces, including the one it started on. This
avoids the usual "self-intersection" problem of rays that start
exactly on a surface, without any epsilons.

```
void dprtTrace_OpenMC(DPRTModel model,
                      DPRTRay *d_rays, DPRTHit *d_hits, int numRays,
                      const int *d_rayMaterials,
                      bool expectModelToBeProperlyEmbedded,
                      uint64_t flags = DPRT_FLAGS_DEFAULT);
```

### Surface materials

For this call, the `userData` passed to `dprtCreateTriangles()` encodes
the materials on the mesh's two sides:

| bits   | meaning (as `int32_t`)              |
|--------|-------------------------------------|
| 63..32 | material on the mesh's *front* side |
| 31..0  | material on the mesh's *back* side  |

```
userData = ((uint64_t)(uint32_t)frontMaterial << 32) | (uint32_t)backMaterial;
```

The front side of a triangle `(a,b,c)` is the side its normal
`cross(b-a,c-a)` points to, the same convention as for the
`DPRT_CULL_*` flags. Material IDs are arbitrary `int32_t` values,
except `DPRT_VOID_MATERIAL` (`-1`), which means void (no material).

A ray that hits a triangle from the front (`dot(normal,dir) < 0`)
*leaves* the front material and *enters* the back material; from the
back, it leaves the back material and enters the front one.

### Ray materials

`d_rayMaterials[i]` (a device array with one `int` per ray) is the
material ray `i` currently travels in, called `M` below.

### Which hits get accepted

Every candidate hit at distance `t` is tested with the rules below,
where `tHit` is the distance of the closest hit accepted so far (it
starts as the ray's `tMax`). Rejected hits are ignored as if the
triangle was not there. `DPRT_CULL_*` flags have no effect on this
call.

**`expectModelToBeProperlyEmbedded = false`**: for models where every
part is a closed shell of its own, with void on the outside, and where
touching parts have separate, coincident surfaces (for example DAGMC
models that were not imprinted and merged; a particle going from
material A into a touching material B then crosses two coincident
surfaces, A→void and void→B). A hit is accepted if

1. `M` is void, the surface enters a non-void material, and `t <= tHit`;
2. `M` is not void, the surface leaves `M`, and `t <= tHit`; or
3. `M` is not void, the surface leaves void and enters a material other
   than `M`, and `t < tHit` (strictly closer).

Everything else is rejected. In particular, a ray never reports a
surface that enters its own material (such as the one it just came in
through), and a ray in void never reports a surface that leaves into
void. Rule 3 catches surfaces of other parts that intrude into `M`;
because it is strict, the hit that leaves `M` (rule 2) wins at a
coincident A→void / void→B pair.

**`expectModelToBeProperlyEmbedded = true`**: for models where touching
parts share a single surface with both materials on its two sides
(for example imprinted and merged DAGMC models). A hit is accepted if
the surface enters a material other than `M` and `t < tHit`.

| ray in `M` hits a surface that ... | not properly embedded | properly embedded |
|---|---|---|
| leaves `M` (into anything)         | accept (`t <= tHit`) | accept if it enters something other than `M` (`t < tHit`) |
| leaves void, enters `X != M`       | accept (`t < tHit`)  | accept (`t < tHit`) |
| enters `M`                         | reject               | reject |
| `M` = void; enters non-void `X`    | accept (`t <= tHit`) | accept (`t < tHit`) |
| any other                          | reject               | accept if it enters something other than `M` |

### Precision notes

`t` and `tHit` are compared in the backend's precision. The OptiX
backends only see candidate hits that the hardware reports, which may
not include hits at *exactly* the current `tHit`; for those, the
`t <= tHit` cases are effectively `t < tHit`.

## Copyright and License

    // Copyright 2025 NVIDIA Corp
    // SPDX-License-Identifier: Apache-2.0

## Building and Usage

Preferred way of using this library is as a git submodule through
cmaked, included in your CMake script via

    add_subdirectory(<path to>/deepeeRT EXCLUDE_FROM_ALL)
	
then linked to your library as

    target_link_libraries(yourLib PUBLIC deepeeRT)

This project uses "modern cmake", so this should pull in all
dependencies, includes, defines, etc.


## Release History

- no releases yet.
