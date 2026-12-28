/*
 * Small SPA POD helper compiled only when SPA headers are available.
 *
 * PipeWire is loaded dynamically at runtime, but the SPA POD wire format is
 * built and parsed by the static inline helpers in the SPA headers. Keeping
 * that work here avoids duplicating the binary POD format in Rust while still
 * keeping the application free of a link-time dependency on libpipewire.
 */

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <spa/buffer/buffer.h>
#include <spa/param/video/raw-utils.h>
#include <spa/pod/pod.h>
#include <spa/utils/hook.h>

_Static_assert(sizeof(struct spa_hook) <= 64, "spa_hook grew beyond reserved storage");

size_t enam_shim_build_video_pod(void *buffer, size_t capacity, uint32_t format,
                                 uint32_t width, uint32_t height)
{
    if (buffer == NULL || capacity < 8)
        return 0;

    struct spa_pod_builder builder = SPA_POD_BUILDER_INIT(buffer, (uint32_t)capacity);
    struct spa_video_info_raw info;
    memset(&info, 0, sizeof(info));
    info.format = (enum spa_video_format)format;
    info.size.width = width;
    info.size.height = height;
    info.framerate.num = 0;
    info.framerate.denom = 1;

    struct spa_pod *pod = spa_format_video_raw_build(&builder, SPA_PARAM_EnumFormat, &info);
    if (pod == NULL || spa_pod_builder_corrupted(&builder))
        return 0;

    uint64_t total = SPA_POD_SIZE(pod);
    if (total > capacity)
        return 0;
    return (size_t)total;
}

int enam_shim_parse_video_pod(const void *pod, size_t size,
                              uint32_t *format, uint32_t *width, uint32_t *height)
{
    if (pod == NULL || size < sizeof(struct spa_pod) || format == NULL || width == NULL ||
        height == NULL)
        return -EINVAL;

    uint64_t total = SPA_POD_SIZE((const struct spa_pod *)pod);
    if (total > size)
        return -EMSGSIZE;

    struct spa_video_info_raw info;
    memset(&info, 0, sizeof(info));
    int res = spa_format_video_raw_parse((const struct spa_pod *)pod, &info);
    if (res < 0)
        return res;
    if (info.size.width == 0 || info.size.height == 0)
        return -EINVAL;

    *format = (uint32_t)info.format;
    *width = info.size.width;
    *height = info.size.height;
    return 0;
}

size_t enam_shim_spa_hook_size(void)
{
    return sizeof(struct spa_hook);
}

size_t enam_shim_spa_buffer_size(void)
{
    return sizeof(struct spa_buffer);
}

size_t enam_shim_spa_data_size(void)
{
    return sizeof(struct spa_data);
}

size_t enam_shim_spa_chunk_size(void)
{
    return sizeof(struct spa_chunk);
}

size_t enam_shim_offsetof_spa_data_data(void)
{
    return offsetof(struct spa_data, data);
}

size_t enam_shim_offsetof_spa_data_chunk(void)
{
    return offsetof(struct spa_data, chunk);
}
