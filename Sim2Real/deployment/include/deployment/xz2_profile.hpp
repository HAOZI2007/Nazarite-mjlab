#pragma once

#include <array>

namespace nazarite::him::xz2_config {

inline constexpr std::array<float, 12> kDefaultJointPosition{
    0, .83F, -1.8702673F, 0, .83F, -1.8604886F,
    0, .83F, -1.8705986F, 0, .83F, -1.8635421F};
inline constexpr std::array<float, 12> kActionOffset{
    -.06695744F, .88075179F, -1.69253779F,
    .06008116F, .87547152F, -1.69792488F,
    .09818785F, .89390472F, -1.62924220F,
    -.10540992F, .89486615F, -1.60956660F};
inline constexpr std::array<float, 12> kActionScale{
    .25F, .25F, .25F, .25F, .25F, .25F,
    .25F, .25F, .25F, .25F, .25F, .25F};
inline constexpr std::array<float, 12> kKp{
    32, 32, 35, 32, 32, 35, 32, 32, 35, 32, 32, 35};
inline constexpr std::array<float, 12> kKd{
    1.9F, 1.9F, 1.8F, 1.9F, 1.9F, 1.8F,
    1.9F, 1.9F, 1.8F, 1.9F, 1.9F, 1.8F};
inline constexpr std::array<float, 12> kJointLower{
    -.523599F, -1.570796F, -2.722714F, -1.047198F, -1.570796F, -2.722714F,
    -1.047198F, -1.570796F, -2.722714F, -.523599F, -1.570796F, -2.722714F};
inline constexpr std::array<float, 12> kJointUpper{
    1.047198F, 1.570796F, -.689405F, .523599F, 1.570796F, -.689405F,
    .523599F, 2.617994F, -.689405F, 1.047198F, 2.617994F, -.689405F};
inline constexpr std::array<float, 12> kStandTarget = kActionOffset;

}  // namespace nazarite::him::xz2_config
