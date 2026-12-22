#pragma once

#include "bow_type.h"

namespace zenslam
{
class viewer_control
{
  public:
    virtual ~viewer_control() = default;

    virtual void              set_step_by_step(bool enabled)      = 0;
    virtual void              process_next_frame()                = 0;
    virtual void              set_localization_mode(bool enabled) = 0;
    virtual void              reset_active_map()                  = 0;
    virtual zenslam::bow_type bow_type() const                    = 0;
    virtual void              bow_type(zenslam::bow_type type)    = 0;
};
} // namespace zenslam
