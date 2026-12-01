/**
   \example python/gray-scott-pybind11/gray-scott-pybind11.cpp
   Gray-Scott reaction-diffusion kernel for the Python example gray-scott-pybind11.py.

   This file is compiled into the Python module gray_scott with pybind11. The C++ class GrayScott
   is used directly from Python, including its constructor, methods and properties. C++ exceptions
   become Python exceptions. See gray-scott-pybind11.py for details.
 */

#include <goopax>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace goopax;

namespace
{
std::vector<goopax_device>& all_devices()
{
    static std::vector<goopax_device> list = devices(env_ALL);
    return list;
}

// device_index < 0 selects the default device.
goopax_device select_device(int device_index)
{
    if (device_index < 0)
    {
        return default_device(env_ALL);
    }
    if (device_index >= static_cast<int>(all_devices().size()))
    {
        throw std::out_of_range("no device with number " + std::to_string(device_index));
    }
    return all_devices()[device_index];
}

class GrayScott
{
public:
    // Model parameters. Python can read and change them as properties.
    float diff_u = 1.0f;
    float diff_v = 0.5f;
    float feed = 0.0545f;
    float kill = 0.062f;

    GrayScott(unsigned int width, unsigned int height, int device_index)
        : device(select_device(device_index))
        , width(width)
        , height(height)
        , u(device, width * height)
        , v(device, width * height)
        , u_new(device, width * height)
        , v_new(device, width * height)
        , image_buffer(device, width * height)
    {
        // Start with U = 1 and V = 0 everywhere. Nothing happens until seed() or set_state() is called.
        u.fill(1.f);
        v.fill(0.f);

        // The grid size is a compile-time constant of the kernel.
        const unsigned int W = width;
        const unsigned int H = height;

        step.assign(device,
                    [W, H](const resource<float>& u, const resource<float>& v, resource<float>& u_new,
                           resource<float>& v_new, gpu_float diff_u, gpu_float diff_v, gpu_float feed, gpu_float kill)
        {
            gpu_for_global(0, W * H, [&](gpu_uint k) // Parallel loop over all grid cells
            {
                gpu_uint x = k % W;
                gpu_uint y = k / W;

                // Neighbour coordinates with periodic boundaries.
                gpu_uint xm = (x + (W - 1)) % W;
                gpu_uint xp = (x + 1) % W;
                gpu_uint ym = ((y + (H - 1)) % H) * W;
                gpu_uint yp = ((y + 1) % H) * W;
                gpu_uint y0 = y * W;

                // 9-point Laplace operator: weight 0.2 for direct neighbours, 0.05 for diagonal
                // neighbours, -1 for the cell itself.
                auto laplace = [&](const resource<float>& f) -> gpu_float
                {
                    return 0.2f * (f[y0 + xm] + f[y0 + xp] + f[ym + x] + f[yp + x])
                           + 0.05f * (f[ym + xm] + f[ym + xp] + f[yp + xm] + f[yp + xp]) - f[k];
                };

                gpu_float uu = u[k];
                gpu_float vv = v[k];
                gpu_float reaction = uu * vv * vv; // U + 2V -> 3V

                u_new[k] = uu + diff_u * laplace(u) - reaction + feed * (1.f - uu);
                v_new[k] = vv + diff_v * laplace(v) + reaction - (feed + kill) * vv;
            });
        });

        seed_kernel.assign(device, [W, H](resource<float>& u, resource<float>& v, gpu_uint cx, gpu_uint cy, gpu_uint r)
        {
            gpu_for_global(0, W * H, [&](gpu_uint k)
            {
                // Distance to the centre, with periodic boundaries.
                gpu_uint dx = (k % W + W - cx) % W;
                gpu_uint dy = (k / W + H - cy) % H;
                dx = min(dx, W - dx);
                dy = min(dy, H - dy);
                gpu_if(dx * dx + dy * dy <= r * r)
                {
                    u[k] = 0.5f;
                    v[k] = 0.25f;
                }
            });
        });

        make_image.assign(device, [W, H](const resource<float>& v, resource<uint8_t>& image, gpu_float scale)
        {
            gpu_for_global(0, W * H, [&](gpu_uint k)
            {
                gpu_float x = clamp(v[k] * scale, 0.f, 255.f);
                image[k] = static_cast<gpu_uint8>(static_cast<gpu_uint>(x));
            });
        });
    }

    std::string device_name() const
    {
        return device.name();
    }

    // Sets the concentrations of U and V, each a sequence of width * height numbers.
    void set_state(const std::vector<float>& new_u, const std::vector<float>& new_v)
    {
        if (new_u.size() != u.size() || new_v.size() != v.size())
        {
            throw std::invalid_argument("set_state: u and v must have width * height elements");
        }
        u.copy_from_host(new_u.data());
        v.copy_from_host(new_v.data());
    }

    // Returns the concentrations of U and V as two lists.
    std::pair<std::vector<float>, std::vector<float>> get_state() const
    {
        return { u.to_vector(), v.to_vector() };
    }

    // Performs the given number of time steps.
    void run(unsigned int steps)
    {
        // Kernel calls are asynchronous. They are queued on the device and executed in order.
        for (unsigned int s = 0; s < steps; ++s)
        {
            step(u, v, u_new, v_new, diff_u, diff_v, feed, kill);
            std::swap(u, u_new);
            std::swap(v, v_new);
        }
        device.wait_all();
    }

    // Sets a round spot of the reaction product, e.g. where the user clicks.
    void seed(unsigned int x, unsigned int y, unsigned int radius)
    {
        seed_kernel(u, v, x, y, radius);
    }

    // Returns one byte per cell, min(255, V * scale), so that Python only needs to look up colours.
    py::bytes image(float scale)
    {
        make_image(v, image_buffer, scale);
        std::string pixels(width * height, '\0');
        image_buffer.copy_to_host(reinterpret_cast<uint8_t*>(pixels.data()));
        return py::bytes(pixels);
    }

    goopax_device device;
    const unsigned int width;
    const unsigned int height;

private:
    // Concentrations of U and V. Two copies each, the kernel reads one and writes the other.
    buffer<float> u, v, u_new, v_new;
    buffer<uint8_t> image_buffer;

    kernel<void(const buffer<float>& u,
                const buffer<float>& v,
                buffer<float>& u_new,
                buffer<float>& v_new,
                float diff_u,
                float diff_v,
                float feed,
                float kill)>
        step;
    kernel<void(buffer<float>& u, buffer<float>& v, unsigned int cx, unsigned int cy, unsigned int r)> seed_kernel;
    kernel<void(const buffer<float>& v, buffer<uint8_t>& image, float scale)> make_image;
};
}

// Defines the Python module gray_scott. Each def() makes a C++ function or member visible in Python.
PYBIND11_MODULE(gray_scott, m)
{
    m.doc() = "Gray-Scott reaction-diffusion with Goopax";

    m.def("devices", []()
    {
        std::vector<std::string> names;
        for (auto& device : all_devices())
        {
            names.push_back(device.name());
        }
        return names;
    }, "Returns the names of all available devices.");

    py::class_<GrayScott>(m, "GrayScott")
        .def(py::init<unsigned int, unsigned int, int>(), py::arg("width"), py::arg("height"), py::arg("device") = -1)
        .def_readonly("width", &GrayScott::width)
        .def_readonly("height", &GrayScott::height)
        .def_property_readonly("device_name", &GrayScott::device_name)
        .def_readwrite("diff_u", &GrayScott::diff_u)
        .def_readwrite("diff_v", &GrayScott::diff_v)
        .def_readwrite("feed", &GrayScott::feed)
        .def_readwrite("kill", &GrayScott::kill)
        .def("set_state", &GrayScott::set_state, py::arg("u"), py::arg("v"))
        .def("get_state", &GrayScott::get_state)
        // Python can run other threads while the GPU is working.
        .def("run", &GrayScott::run, py::arg("steps"), py::call_guard<py::gil_scoped_release>())
        .def("seed", &GrayScott::seed, py::arg("x"), py::arg("y"), py::arg("radius"))
        .def("image", &GrayScott::image, py::arg("scale"));
}
