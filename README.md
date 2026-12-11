# TritonRoute-WXL
**TritonRoute-WXL**, which is built on the open source detailed router 
TritonRoute, 
is an open source router for modern industrial designs. 
The router consists of several main building blocks, including 
pin access analysis, global routing, track assignment, detailed routing, 
and a DRC engine. 
TritonRoute-WXL was developed by graduate students Lutong Wang and Bangqi Xu at 
UC San Diego in La Jolla, California.

TritonRoute-WXL provides industry standard LEF/DEF interface with 
support of [ISPD-2018](http://www.ispd.cc/contests/18/) and 
[ISPD-2019](http://www.ispd.cc/contests/19/) contest-compatible route guide 
format. In addition, it provides a global-detailed routing interface
that is compatibale with existing contest-based interface.

## Installation ##
TritonRoute-WXL is tested in 64-bit CentOS 6/7 environments with the following
prerequisites:
* A compatible C++ compiler supporting C++17 (GCC 7 and above)
* Boost >= 1.68.0
* OpenMP >= 4.5
* Bison >= 3.0.4
* zlib >= 1.2.7
* CMake >= 3.1

Build a Release executable from the repository root.

```sh
git clone https://github.com/ABKGroup/TritonRoute-WXL.git
cd TritonRoute-WXL
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Run detailed routing with an existing guide.

```sh
./build/TritonRoute -lef tech.lef -def design.def -guide route.guide -output routed.def
```

For global and detailed routing, place the FLUTE tables in the working directory and omit the guide argument.

```sh
cp src/gr/flute/POST9.dat src/gr/flute/POWV9.dat .
./build/TritonRoute -lef tech.lef -def design.def -output routed.def
```

## Development and validation

The [refactor qualification record](docs/refactor-status.md) links the production changes, build checks, and per-case routing and performance comparisons.

## Supported Technologies ##
* ISPD-2018 and ISPD-2019 Initial Detailed Routing Contests 

## References ##
Please cite the following paper(s) for publication:
* A. B. Kahng, L. Wang and B. Xu, "TritonRoute: The Open Source Detailed Router", IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (2020), doi:10.1109/TCAD.2020.3003234.
* A. B. Kahng, L. Wang and B. Xu, "The Tao of PAO: Anatomy of a Pin Access Oracle for Detailed Routing", Proc. ACM/IEEE Design Automation Conf., 2020, pp. 1-6.

## License ##
* [BSD 3-clause License](LICENSE) 


