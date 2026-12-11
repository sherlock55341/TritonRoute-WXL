// Build against either revision's src directory, linking db/infra/frPoint.cpp
// and db/infra/frBox.cpp. Coordinates and translations below are in DBU.
#include "db/infra/frBox.h"
#include "db/infra/frTransform.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {

using namespace fr;

// Images of the X and Y unit vectors, using DEF's eight orthogonal orientations.
struct Orientation {
  frOrientEnum name;
  int xx, xy, yx, yy;

  frPoint apply(const frPoint& point, const frPoint& origin) const {
    return {origin.x() + xx * point.x() + yx * point.y(),
            origin.y() + xy * point.x() + yy * point.y()};
  }
};

constexpr Orientation orientations[] = {
    {frcR0, 1, 0, 0, 1},    {frcR90, 0, 1, -1, 0},
    {frcR180, -1, 0, 0, -1}, {frcR270, 0, -1, 1, 0},
    {frcMY, -1, 0, 0, 1},   {frcMX, 1, 0, 0, -1},
    {frcMYR90, 0, -1, -1, 0}, {frcMXR90, 0, 1, 1, 0}};

void require(bool condition, const Orientation& orientation, const char* operation) {
  if (!condition) {
    std::cerr << operation << " failed for " << frOrient(orientation.name).getName() << '\n';
    std::exit(1);
  }
}

void checkBox(const Orientation& orientation, const frPoint& origin, frBox box) {
  const std::array<frPoint, 4> corners = {
      box.lowerLeft(), {box.left(), box.top()}, {box.right(), box.bottom()}, box.upperRight()};
  auto low = orientation.apply(corners.front(), origin);
  auto high = low;
  for (const auto& corner : corners) {
    const auto point = orientation.apply(corner, origin);
    low.set(std::min(low.x(), point.x()), std::min(low.y(), point.y()));
    high.set(std::max(high.x(), point.x()), std::max(high.y(), point.y()));
  }
  box.transform(frTransform(origin, orientation.name));
  require(box.lowerLeft() == low && box.upperRight() == high, orientation, "box transform");
  require(box.contains(low) && box.contains(high), orientation, "closed box endpoints");
}

} // namespace

int main() {
  using namespace fr;
  const frCoord large = std::numeric_limits<frCoord>::max() - 1024;
  for (const auto& orientation : orientations) {
    for (const frPoint origin : {frPoint{}, frPoint{-37, 19}, frPoint{large, -large}}) {
      frTransform transform(origin, orientation.name);
      frTransform inverse;
      transform.revert(inverse);
      for (const frPoint input : {frPoint{}, frPoint{-21, 13}, frPoint{7, -5}}) {
        auto point = input;
        point.transform(transform);
        require(point == orientation.apply(input, origin), orientation, "point transform");
        point.transform(inverse);
        require(point == input, orientation, "inverse transform");
      }
      checkBox(orientation, origin, {-21, -5, 7, 13});
      checkBox(orientation, origin, {7, 13, 7, 13});
      checkBox(orientation, origin, {-21, 13, 7, 13});
    }
  }
}
