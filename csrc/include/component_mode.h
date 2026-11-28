// Component layouts of the grid, selected by SparseGrid.component_mode_id (igrid/model/grid.py, igrid/model/utils.py):
// log R and log S (prefix before the residual is added), plus the view-dependent residual without its DC term
// (24 coefficients), or with DC (27 coefficients: the final stage).
#pragma once
#include <stdint.h>

constexpr int32_t MODE_LOG_INTRINSIC = 8;               // log R, log S, no residual
constexpr int32_t MODE_LOG_INTRINSIC_RESIDUAL = 9;      // + residual without DC
constexpr int32_t MODE_LOG_INTRINSIC_RESIDUAL_DC = 10;  // + residual with DC
