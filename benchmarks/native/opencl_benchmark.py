#!/usr/bin/env python3
"""Standalone Mandelbrot OpenCL benchmark with device-side event profiling."""

from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass


CL_SUCCESS = 0
CL_DEVICE_NOT_FOUND = -1
CL_DEVICE_TYPE_GPU = 1 << 2
CL_DEVICE_NAME = 0x102B
CL_DEVICE_VENDOR = 0x102C
CL_DEVICE_VERSION = 0x102F
CL_DRIVER_VERSION = 0x102D
CL_PLATFORM_NAME = 0x0902
CL_CONTEXT_PLATFORM = 0x1084
CL_QUEUE_PROFILING_ENABLE = 1 << 1
CL_MEM_WRITE_ONLY = 1 << 1
CL_TRUE = 1
CL_PROGRAM_BUILD_LOG = 0x1183
CL_PROFILING_COMMAND_START = 0x1282
CL_PROFILING_COMMAND_END = 0x1283

cl_int = C.c_int32
cl_uint = C.c_uint32
cl_ulong = C.c_uint64
cl_float = C.c_float
cl_size_t = C.c_size_t
cl_platform_id = C.c_void_p
cl_device_id = C.c_void_p
cl_context = C.c_void_p
cl_command_queue = C.c_void_p
cl_program = C.c_void_p
cl_kernel = C.c_void_p
cl_mem = C.c_void_p
cl_event = C.c_void_p


KERNEL_SOURCE = r"""
__kernel void mandelbrot(
    __global uint *iterations,
    const uint width,
    const uint height,
    const uint max_iter,
    const float center_x,
    const float center_y,
    const float scale)
{
    const uint x = get_global_id(0);
    const uint y = get_global_id(1);
    if (x >= width || y >= height) return;

    const float aspect = (float)width / (float)height;
    const float nx = ((float)x + 0.5f) / (float)width - 0.5f;
    const float ny = 0.5f - ((float)y + 0.5f) / (float)height;
    const float cr = center_x + nx * 4.0f * aspect * scale;
    const float ci = center_y + ny * 4.0f * scale;

    float zr = 0.0f;
    float zi = 0.0f;
    uint count = 0;
    for (uint i = 0; i < max_iter; ++i) {
        const float zr2 = zr * zr;
        const float zi2 = zi * zi;
        if (zr2 + zi2 > 4.0f) break;
        zi = 2.0f * zr * zi + ci;
        zr = zr2 - zi2 + cr;
        ++count;
    }
    iterations[y * width + x] = count;
}
"""


@dataclass
class Result:
    width: int
    height: int
    max_iter: int
    frames: int
    kernel_mean_ms: float
    kernel_median_ms: float
    kernel_p95_ms: float
    wall_mean_ms: float
    kernel_fps: float
    megapixels_per_second: float
    billion_iterations_per_second: float
    average_iterations_per_pixel: float
    checksum: int


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1)
    return ordered[index]


class OpenCL:
    def __init__(self) -> None:
        self.lib = C.WinDLL("OpenCL.dll") if hasattr(C, "WinDLL") else C.CDLL("libOpenCL.so")
        self._bind()

    def _bind(self) -> None:
        L = self.lib
        L.clGetPlatformIDs.argtypes = [cl_uint, C.POINTER(cl_platform_id), C.POINTER(cl_uint)]
        L.clGetPlatformIDs.restype = cl_int
        L.clGetPlatformInfo.argtypes = [cl_platform_id, cl_uint, cl_size_t, C.c_void_p, C.POINTER(cl_size_t)]
        L.clGetPlatformInfo.restype = cl_int
        L.clGetDeviceIDs.argtypes = [cl_platform_id, cl_ulong, cl_uint, C.POINTER(cl_device_id), C.POINTER(cl_uint)]
        L.clGetDeviceIDs.restype = cl_int
        L.clGetDeviceInfo.argtypes = [cl_device_id, cl_uint, cl_size_t, C.c_void_p, C.POINTER(cl_size_t)]
        L.clGetDeviceInfo.restype = cl_int
        L.clCreateContext.argtypes = [C.c_void_p, cl_uint, C.POINTER(cl_device_id), C.c_void_p, C.c_void_p, C.POINTER(cl_int)]
        L.clCreateContext.restype = cl_context
        L.clCreateCommandQueue.argtypes = [cl_context, cl_device_id, cl_ulong, C.POINTER(cl_int)]
        L.clCreateCommandQueue.restype = cl_command_queue
        L.clCreateProgramWithSource.argtypes = [cl_context, cl_uint, C.POINTER(C.c_char_p), C.POINTER(cl_size_t), C.POINTER(cl_int)]
        L.clCreateProgramWithSource.restype = cl_program
        L.clBuildProgram.argtypes = [cl_program, cl_uint, C.POINTER(cl_device_id), C.c_char_p, C.c_void_p, C.c_void_p]
        L.clBuildProgram.restype = cl_int
        L.clGetProgramBuildInfo.argtypes = [cl_program, cl_device_id, cl_uint, cl_size_t, C.c_void_p, C.POINTER(cl_size_t)]
        L.clGetProgramBuildInfo.restype = cl_int
        L.clCreateKernel.argtypes = [cl_program, C.c_char_p, C.POINTER(cl_int)]
        L.clCreateKernel.restype = cl_kernel
        L.clCreateBuffer.argtypes = [cl_context, cl_ulong, cl_size_t, C.c_void_p, C.POINTER(cl_int)]
        L.clCreateBuffer.restype = cl_mem
        L.clSetKernelArg.argtypes = [cl_kernel, cl_uint, cl_size_t, C.c_void_p]
        L.clSetKernelArg.restype = cl_int
        L.clEnqueueNDRangeKernel.argtypes = [cl_command_queue, cl_kernel, cl_uint, C.POINTER(cl_size_t), C.POINTER(cl_size_t), C.POINTER(cl_size_t), cl_uint, C.POINTER(cl_event), C.POINTER(cl_event)]
        L.clEnqueueNDRangeKernel.restype = cl_int
        L.clWaitForEvents.argtypes = [cl_uint, C.POINTER(cl_event)]
        L.clWaitForEvents.restype = cl_int
        L.clGetEventProfilingInfo.argtypes = [cl_event, cl_uint, cl_size_t, C.c_void_p, C.POINTER(cl_size_t)]
        L.clGetEventProfilingInfo.restype = cl_int
        L.clEnqueueReadBuffer.argtypes = [cl_command_queue, cl_mem, cl_uint, cl_size_t, cl_size_t, C.c_void_p, cl_uint, C.POINTER(cl_event), C.POINTER(cl_event)]
        L.clEnqueueReadBuffer.restype = cl_int
        for name, args in {
            "clReleaseEvent": [cl_event], "clReleaseMemObject": [cl_mem],
            "clReleaseKernel": [cl_kernel], "clReleaseProgram": [cl_program],
            "clReleaseCommandQueue": [cl_command_queue], "clReleaseContext": [cl_context]
        }.items():
            fn = getattr(L, name)
            fn.argtypes = args
            fn.restype = cl_int

    @staticmethod
    def check(code: int, operation: str) -> None:
        if code != CL_SUCCESS:
            raise RuntimeError(f"{operation} failed with OpenCL error {code}")

    def info_string(self, function, handle, parameter: int) -> str:
        size = cl_size_t()
        self.check(function(handle, parameter, 0, None, C.byref(size)), "query info size")
        value = C.create_string_buffer(size.value)
        self.check(function(handle, parameter, size.value, value, None), "query info")
        return value.value.decode(errors="replace")

    def select_gpu(self) -> tuple[cl_platform_id, cl_device_id]:
        count = cl_uint()
        self.check(self.lib.clGetPlatformIDs(0, None, C.byref(count)), "clGetPlatformIDs")
        platforms = (cl_platform_id * count.value)()
        self.check(self.lib.clGetPlatformIDs(count, platforms, None), "clGetPlatformIDs")
        candidates: list[tuple[str, cl_platform_id, cl_device_id]] = []
        for platform in platforms:
            device_count = cl_uint()
            status = self.lib.clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, None, C.byref(device_count))
            if status == CL_DEVICE_NOT_FOUND or device_count.value == 0:
                continue
            self.check(status, "clGetDeviceIDs")
            devices = (cl_device_id * device_count.value)()
            self.check(self.lib.clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, device_count, devices, None), "clGetDeviceIDs")
            for device in devices:
                name = self.info_string(self.lib.clGetDeviceInfo, device, CL_DEVICE_NAME)
                candidates.append((name, platform, device))
        if not candidates:
            raise RuntimeError("No OpenCL GPU device found")
        return next(((p, d) for name, p, d in candidates if "NVIDIA" in name.upper()), (candidates[0][1], candidates[0][2]))


class Benchmark:
    def __init__(self, cl: OpenCL) -> None:
        self.cl = cl
        self.platform, self.device = cl.select_gpu()
        self.device_array = (cl_device_id * 1)(self.device)
        error = cl_int()
        properties = (C.c_ssize_t * 3)(CL_CONTEXT_PLATFORM, int(self.platform), 0)
        self.context = cl.lib.clCreateContext(properties, 1, self.device_array, None, None, C.byref(error))
        cl.check(error.value, "clCreateContext")
        self.queue = cl.lib.clCreateCommandQueue(self.context, self.device, CL_QUEUE_PROFILING_ENABLE, C.byref(error))
        cl.check(error.value, "clCreateCommandQueue")
        source = KERNEL_SOURCE.encode()
        sources = (C.c_char_p * 1)(source)
        lengths = (cl_size_t * 1)(len(source))
        self.program = cl.lib.clCreateProgramWithSource(self.context, 1, sources, lengths, C.byref(error))
        cl.check(error.value, "clCreateProgramWithSource")
        status = cl.lib.clBuildProgram(self.program, 1, self.device_array, b"-cl-std=CL1.2", None, None)
        if status != CL_SUCCESS:
            log = cl.info_string(cl.lib.clGetProgramBuildInfo, self.program, CL_PROGRAM_BUILD_LOG)
            raise RuntimeError(f"OpenCL build failed ({status}):\n{log}")
        self.kernel = cl.lib.clCreateKernel(self.program, b"mandelbrot", C.byref(error))
        cl.check(error.value, "clCreateKernel")

    def device_metadata(self) -> dict[str, str]:
        L = self.cl.lib
        return {
            "platform": self.cl.info_string(L.clGetPlatformInfo, self.platform, CL_PLATFORM_NAME),
            "device": self.cl.info_string(L.clGetDeviceInfo, self.device, CL_DEVICE_NAME),
            "vendor": self.cl.info_string(L.clGetDeviceInfo, self.device, CL_DEVICE_VENDOR),
            "opencl": self.cl.info_string(L.clGetDeviceInfo, self.device, CL_DEVICE_VERSION),
            "driver": self.cl.info_string(L.clGetDeviceInfo, self.device, CL_DRIVER_VERSION),
        }

    def run(self, width: int, height: int, max_iter: int, warmup: int, frames: int) -> Result:
        error = cl_int()
        output_size = width * height * C.sizeof(cl_uint)
        output = self.cl.lib.clCreateBuffer(self.context, CL_MEM_WRITE_ONLY, output_size, None, C.byref(error))
        self.cl.check(error.value, "clCreateBuffer")
        arguments = [
            cl_mem(output), cl_uint(width), cl_uint(height), cl_uint(max_iter),
            cl_float(0.0), cl_float(1.0), cl_float(0.25)
        ]
        for index, argument in enumerate(arguments):
            self.cl.check(self.cl.lib.clSetKernelArg(self.kernel, index, C.sizeof(argument), C.byref(argument)), f"clSetKernelArg({index})")
        local = (cl_size_t * 2)(16, 16)
        global_size = (cl_size_t * 2)(math.ceil(width / 16) * 16, math.ceil(height / 16) * 16)

        def launch() -> tuple[float, float]:
            event = cl_event()
            wall_start = time.perf_counter_ns()
            self.cl.check(self.cl.lib.clEnqueueNDRangeKernel(self.queue, self.kernel, 2, None, global_size, local, 0, None, C.byref(event)), "clEnqueueNDRangeKernel")
            self.cl.check(self.cl.lib.clWaitForEvents(1, C.byref(event)), "clWaitForEvents")
            wall_ms = (time.perf_counter_ns() - wall_start) / 1e6
            start = cl_ulong()
            end = cl_ulong()
            self.cl.check(self.cl.lib.clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, C.sizeof(start), C.byref(start), None), "profiling start")
            self.cl.check(self.cl.lib.clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, C.sizeof(end), C.byref(end), None), "profiling end")
            self.cl.lib.clReleaseEvent(event)
            return (end.value - start.value) / 1e6, wall_ms

        for _ in range(warmup):
            launch()
        kernel_times: list[float] = []
        wall_times: list[float] = []
        for _ in range(frames):
            kernel_ms, wall_ms = launch()
            kernel_times.append(kernel_ms)
            wall_times.append(wall_ms)

        host = (cl_uint * (width * height))()
        self.cl.check(self.cl.lib.clEnqueueReadBuffer(self.queue, output, CL_TRUE, 0, output_size, host, 0, None, None), "clEnqueueReadBuffer")
        checksum = sum(host)
        mean_ms = statistics.fmean(kernel_times)
        seconds = mean_ms / 1000
        pixels = width * height
        result = Result(
            width=width, height=height, max_iter=max_iter, frames=frames,
            kernel_mean_ms=mean_ms,
            kernel_median_ms=statistics.median(kernel_times),
            kernel_p95_ms=percentile(kernel_times, 0.95),
            wall_mean_ms=statistics.fmean(wall_times),
            kernel_fps=1000 / mean_ms,
            megapixels_per_second=pixels / seconds / 1e6,
            billion_iterations_per_second=checksum / seconds / 1e9,
            average_iterations_per_pixel=checksum / pixels,
            checksum=checksum,
        )
        self.cl.lib.clReleaseMemObject(output)
        return result

    def close(self) -> None:
        self.cl.lib.clReleaseKernel(self.kernel)
        self.cl.lib.clReleaseProgram(self.program)
        self.cl.lib.clReleaseCommandQueue(self.queue)
        self.cl.lib.clReleaseContext(self.context)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=256)
    parser.add_argument("--resolutions", nargs="+", default=["1280x720", "1920x1080", "3840x2160"])
    args = parser.parse_args()
    benchmark = Benchmark(OpenCL())
    try:
        print(json.dumps({"device": benchmark.device_metadata()}, ensure_ascii=False))
        for resolution in args.resolutions:
            width, height = map(int, resolution.lower().split("x", 1))
            result = benchmark.run(width, height, args.iterations, args.warmup, args.frames)
            print(json.dumps(asdict(result), ensure_ascii=False))
    finally:
        benchmark.close()


if __name__ == "__main__":
    main()
