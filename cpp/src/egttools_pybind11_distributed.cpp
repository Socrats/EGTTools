/** Copyright (c) 2022-2023  Elias Fernandez
*
* This file is part of EGTtools.
*
* EGTtools is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* EGTtools is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with EGTtools.  If not, see <http://www.gnu.org/licenses/>
*/

#include <pybind11/pybind11.h>
#include <egttools/OpenMPStatus.hpp>
#include <egttools/BLASLAPACKStatus.hpp>
#include <egttools/BoostStatus.hpp>
#include <egttools/ARPACKStatus.hpp>
#include <egttools/PETScStatus.hpp>

#include "version.h"

namespace py = pybind11;
using namespace std::string_literals;

void init_distributions(py::module_ &);

void init_games(const py::module_ &);

void init_behaviors(py::module_ &);

void init_structure(py::module_ &);

void init_methods(py::module_ &);

void init_datastructures(py::module_ &);

void init_random(py::module_ &);

void init_evolvers(py::module_ &);

void init_networks(py::module_ &);

PYBIND11_MODULE(numerical_, m) {
    // Version: EGTTOOLS_VERSION_STRING is already a string literal from the generated version.h
    m.attr("__version__") = EGTTOOLS_VERSION_STRING;
    m.attr("__version_info__") = py::make_tuple(
            EGTTOOLS_VERSION_MAJOR, EGTTOOLS_VERSION_MINOR, EGTTOOLS_VERSION_PATCH);
    m.attr("__init__") = py::str(
        "The `numerical` module contains optimized "
        "functions and classes to simulate evolutionary dynamics in large populations.");
    m.def("is_openmp_enabled", &egttools::is_openmp_enabled,
      "Check if EGTtools was compiled with OpenMP support.");
    m.def("is_blas_lapack_enabled", &egttools::is_blas_lapack_enabled,
      "Check if EGTtools was compiled with BLAS/LAPACK acceleration.");
    m.def("is_boost_enabled", &egttools::is_boost_enabled,
      "Check if EGTtools was compiled with Boost support.");
    m.def("is_arpack_enabled", &egttools::is_arpack_enabled,
      "Check if EGTtools was compiled with ARPACK eigensolver support.");
    m.def("is_petsc_enabled", &egttools::is_petsc_enabled,
      "Check if EGTtools was compiled with PETSc/SLEPc MPI eigensolver support.");

    m.attr("USES_BOOST") = true;

    m.doc() =
            "The `numerical` module contains optimized functions and classes to simulate "
            "evolutionary dynamics in large populations. This module is written in C++.";

    // Now we define a submodule
    auto mGames = m.def_submodule("games");
    auto mBehaviors = m.def_submodule("behaviors");
    auto mStructure = m.def_submodule("structure");
    auto mData = m.def_submodule("DataStructures");
    auto mDistributions = m.def_submodule("distributions");
    auto mRandom = m.def_submodule("random");

    mGames.attr("__init__") = py::str("The `egttools.numerical.games` submodule contains the available games.");
    mBehaviors.attr("__init__") = py::str(
        "The `egttools.numerical.behaviors` submodule contains the available strategies to evolve.");
    mStructure.attr("__init__") = py::str(
        "The `egttools.numerical.structure` submodule contains population structures.");
    mData.attr("__init__") = py::str(
        "The `egttools.numerical.DataStructures` submodule contains helpful data structures.");
    mDistributions.attr("__init__") = py::str(
        "The `egttools.numerical.distributions` submodule contains "
        "functions and classes that produce stochastic distributions.");
    mRandom.attr("__init__") = py::str(
        "The `egttools.numerical.random` submodule contains functions to generate random seeds."
    );

    init_distributions(mDistributions);
    init_games(mGames);
    init_behaviors(mBehaviors);
    init_structure(mStructure);
    init_datastructures(mData);
    init_methods(m);
    init_random(mRandom);
    init_evolvers(m);

    // New structured-population core; private until it replaces the 0.2.0 network classes (NET-13).
    auto mNetworks = m.def_submodule("_networks");
    mNetworks.attr("__doc__") = py::str("Private: the new structured-population core (graphs and structures).");
    init_networks(mNetworks);
}
