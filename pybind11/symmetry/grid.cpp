// Local reduction of disjoint real-space grid orbits. MPI routing stays in Python.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <numeric>
#include <vector>
#include <omp.h>

namespace py = pybind11;
using Index = py::ssize_t;
template <typename T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

class GridGroups {
    std::vector<Index> offsets, points;
    int threads;

public:
    GridGroups(const Array<Index>& labels, int workers)
        : threads(std::min(workers, omp_get_max_threads())) {
        if (labels.ndim() != 1 || labels.size() == 0 || workers < 1)
            throw py::value_error("Expected local grid labels and a positive worker count");
        const auto id = labels.unchecked<1>();
        Index groups = 0;
        for (Index p = 0; p < labels.size(); ++p) {
            if (id(p) < 0 || id(p) >= labels.size())
                throw py::value_error("Invalid local orbit index");
            groups = std::max(groups, id(p) + 1);
        }
        offsets.resize(groups + 1);
        points.resize(labels.size());
        for (Index p = 0; p < labels.size(); ++p) ++offsets[id(p) + 1];
        if (std::find(offsets.begin() + 1, offsets.end(), 0) != offsets.end())
            throw py::value_error("Expected contiguous local orbit labels");
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto cursor = offsets;
        for (Index p = 0; p < labels.size(); ++p) points[cursor[id(p)]++] = p;
    }

    // The local-only case fuses summation and write-back. A distributed
    // orbit instead sends one partial sum, then expands the returned mean.
    template <bool sum, bool expand>
    py::array_t<double> apply(const Array<double>& values) const {
        const Index n = points.size(), groups = offsets.size() - 1;
        if (values.ndim() != 1 || values.size() != (sum ? n : groups))
            throw py::value_error("Wrong grid or orbit count");
        py::array_t<double> result(expand ? n : groups);
        const double* src = values.data();
        double* dst = result.mutable_data();
        {
            py::gil_scoped_release release;
            // Each point belongs to exactly one group. No atomics or private grids.
            #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1 && n >= 16384)
            for (Index g = 0; g < groups; ++g) {
                const Index a = offsets[g], b = offsets[g+1];
                double value = 0.;
                if constexpr (sum) {
                    for (Index p = a; p < b; ++p) value += src[points[p]];
                    if constexpr (expand) value /= b-a;
                } else {
                    value = src[g];
                }
                if constexpr (expand) {
                    for (Index p = a; p < b; ++p) dst[points[p]] = value;
                } else {
                    dst[g] = value;
                }
            }
        }
        return result;
    }
};

PYBIND11_MODULE(_naolab_grid, m) {
    py::class_<GridGroups>(m, "GridGroups")
        .def(py::init<const Array<Index>&, int>())
        .def("average", &GridGroups::apply<true, true>)
        .def("sum", &GridGroups::apply<true, false>)
        .def("expand", &GridGroups::apply<false, true>);
}
