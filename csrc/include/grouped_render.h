#pragma once
#include <cstdlib>

// Grouped rendering is on unless IGRID_RENDER_GROUPED=0; set_grouped_render
// (Python binding) switches it at run time for comparisons. Inline: one flag shared by all translation units.
inline bool& grouped_render_flag() {
    static bool enabled = [] {
        const char* value = std::getenv("IGRID_RENDER_GROUPED");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}
inline bool grouped_render_enabled() { return grouped_render_flag(); }
