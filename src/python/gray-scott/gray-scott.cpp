/**
   \example python/gray-scott/gray-scott.cpp
   Gray-Scott reaction-diffusion kernel for the Python example gray-scott.py.

   This file is compiled into a shared library with a small C interface, which the Python
   script loads with ctypes. See gray-scott.py for details.
 */

#include <goopax>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

using namespace goopax;

namespace
{
std::string last_error;

std::vector<goopax_device>& all_devices()
{
    static std::vector<goopax_device> list = devices(env_ALL);
    return list;
}

struct gray_scott
{
    goopax_device device;
    unsigned int width;
    unsigned int height;

    // Concentrations of U and V. Two copies each, the kernel reads one and writes the other.
    buffer<float> u, v, u_new, v_new;

    kernel<void(const buffer<float>& u,
                const buffer<float>& v,
                buffer<float>& u_new,
                buffer<float>& v_new,
                float diff_u,
                float diff_v,
                float feed,
                float kill)>
        step;

    // Sets a round spot of the reaction product, e.g. where the user clicks.
    kernel<void(buffer<float>& u, buffer<float>& v, unsigned int cx, unsigned int cy, unsigned int r)> seed;

    // Converts V into one byte per cell for display, so that Python only needs to look up colours.
    buffer<uint8_t> image;
    kernel<void(const buffer<float>& v, buffer<uint8_t>& image, float scale)> make_image;

    gray_scott(goopax_device device_, unsigned int width_, unsigned int height_)
        : device(device_)
        , width(width_)
        , height(height_)
        , u(device, width_ * height_)
        , v(device, width_ * height_)
        , u_new(device, width_ * height_)
        , v_new(device, width_ * height_)
        , image(device, width_ * height_)
    {
        // The grid size is a compile-time constant of the kernel.
        const unsigned int W = width;
        const unsigned int H = height;

        step.assign(device,
                    [W, H](const resource<float>& u,
                           const resource<float>& v,
                           resource<float>& u_new,
                           resource<float>& v_new,
                           gpu_float diff_u,
                           gpu_float diff_v,
                           gpu_float feed,
                           gpu_float kill) {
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

                                           // 9-point Laplace operator: weight 0.2 for direct
                                           // neighbours, 0.05 for diagonal neighbours, -1 for the
                                           // cell itself.
                                           auto laplace = [&](const resource<float>& f) -> gpu_float {
                                               return 0.2f * (f[y0 + xm] + f[y0 + xp] + f[ym + x] + f[yp + x])
                                                      + 0.05f * (f[ym + xm] + f[ym + xp] + f[yp + xm] + f[yp + xp])
                                                      - f[k];
                                           };

                                           gpu_float uu = u[k];
                                           gpu_float vv = v[k];
                                           gpu_float reaction = uu * vv * vv; // U + 2V -> 3V

                                           u_new[k] = uu + diff_u * laplace(u) - reaction + feed * (1.f - uu);
                                           v_new[k] = vv + diff_v * laplace(v) + reaction - (feed + kill) * vv;
                                       });
                    });

        seed.assign(device,
                    [W, H](resource<float>& u, resource<float>& v, gpu_uint cx, gpu_uint cy, gpu_uint r) {
                        gpu_for_global(0, W * H, [&](gpu_uint k) {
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

        make_image.assign(device, [W, H](const resource<float>& v, resource<uint8_t>& image, gpu_float scale) {
            gpu_for_global(0, W * H, [&](gpu_uint k) {
                gpu_float x = clamp(v[k] * scale, 0.f, 255.f);
                image[k] = static_cast<gpu_uint8>(static_cast<gpu_uint>(x));
            });
        });
    }

    void run(unsigned int steps, float diff_u, float diff_v, float feed, float kill)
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
};

// Calls func and converts C++ exceptions into an error code, as exceptions must not
// propagate into Python.
template<class F>
int guarded(F func)
{
    try
    {
        func();
        return 0;
    }
    catch (const std::exception& e)
    {
        last_error = e.what();
    }
    catch (...)
    {
        last_error = "unknown error";
    }
    return -1;
}
}

EXPORT const char* gs_last_error()
{
    return last_error.c_str();
}

EXPORT int gs_device_count()
{
    int count = -1;
    guarded([&]() { count = static_cast<int>(all_devices().size()); });
    return count;
}

EXPORT const char* gs_device_name(int index)
{
    const char* name = "";
    guarded([&]() { name = all_devices().at(index).name(); });
    return name;
}

// device_index < 0 selects the default device.
EXPORT void* gs_create(int device_index, unsigned int width, unsigned int height)
{
    gray_scott* sim = nullptr;
    guarded([&]() {
        goopax_device device = (device_index < 0) ? default_device(env_ALL) : all_devices().at(device_index);
        sim = new gray_scott(device, width, height);
    });
    return sim;
}

EXPORT void gs_destroy(void* sim)
{
    delete static_cast<gray_scott*>(sim);
}

EXPORT const char* gs_get_device_name(void* sim)
{
    return static_cast<gray_scott*>(sim)->device.name();
}

EXPORT int gs_set_state(void* sim, const float* u, const float* v)
{
    return guarded([&]() {
        auto& s = *static_cast<gray_scott*>(sim);
        s.u.copy_from_host(u);
        s.v.copy_from_host(v);
    });
}

EXPORT int gs_get_state(void* sim, float* u, float* v)
{
    return guarded([&]() {
        auto& s = *static_cast<gray_scott*>(sim);
        s.u.copy_to_host(u);
        s.v.copy_to_host(v);
    });
}

EXPORT int gs_seed(void* sim, unsigned int x, unsigned int y, unsigned int radius)
{
    return guarded([&]() {
        auto& s = *static_cast<gray_scott*>(sim);
        s.seed(s.u, s.v, x, y, radius);
    });
}

// Writes width * height bytes, min(255, V * scale) for each cell.
EXPORT int gs_get_image(void* sim, uint8_t* pixels, float scale)
{
    return guarded([&]() {
        auto& s = *static_cast<gray_scott*>(sim);
        s.make_image(s.v, s.image, scale);
        s.image.copy_to_host(pixels);
    });
}

EXPORT int gs_run(void* sim, unsigned int steps, float diff_u, float diff_v, float feed, float kill)
{
    return guarded([&]() { static_cast<gray_scott*>(sim)->run(steps, diff_u, diff_v, feed, kill); });
}
