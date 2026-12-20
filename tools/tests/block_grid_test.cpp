#include "frDesign.h"

#include <algorithm>
#include <memory>
#include <stdexcept>

using namespace fr;

int main() {
  frBlock block;
  frBox box(-4, -3, 2, 1);
  block.getBoundaryBBox(box);
  if (!(box == frBox(-4, -3, 2, 1))) {
    throw std::runtime_error("empty boundary changed caller's box");
  }
  auto &boundaries = block.getBoundaries();
  boundaries.emplace_back();
  boundaries.back().setPoints({{3, 5}, {31, 5}, {31, 27}, {3, 27}});
  block.getBBox(box);
  if (!(box == frBox(3, 5, 31, 27))) {
    throw std::runtime_error("first boundary must replace caller's box");
  }
  boundaries.emplace_back();
  boundaries.back().setPoints({{-3, 9}, {24, 9}, {24, 38}, {-3, 38}});
  block.getBoundaryBBox(box);
  if (!(box == frBox(-3, 5, 31, 38))) {
    throw std::runtime_error("boundary union");
  }

  frBlock master;
  master.getBoundaries().emplace_back();
  master.getBoundaries().back().setPoints({{0, 0}, {5, 0}, {5, 5}, {0, 5}});
  auto inst = std::make_unique<frInst>();
  inst->setRefBlock(&master);
  inst->setOrigin({40, 15});
  block.addInst(inst);
  auto term = std::make_unique<frTerm>("pad");
  auto pin = std::make_unique<frPin>();
  auto rect = std::make_unique<frRect>();
  rect->setBBox({1, -8, 4, 6});
  std::unique_ptr<frPinFig> figure = std::move(rect);
  pin->addPinFig(figure);
  term->addPin(pin);
  block.addTerm(term);
  block.getBBox(box);
  if (!(box == frBox(-3, -8, 45, 38))) {
    throw std::runtime_error("block must also include instances and pin figures");
  }

  auto &patterns = block.getGCellPatterns();
  patterns.resize(2);
  for (auto &pattern: patterns) {
    pattern.setStartCoord(0);
    pattern.setCount(4);
    pattern.setSpacing(10);
  }
  const int xs[] = {-3, 10, 20, 30, 31};
  const int ys[] = {5, 10, 20, 30, 38};
  for (int x = -1; x <= 4; ++x) {
    for (int y = -1; y <= 4; ++y) {
      const int i = std::clamp(x, 0, 3);
      const int j = std::clamp(y, 0, 3);
      block.getGCellBox({x, y}, box);
      if (!(box == frBox(xs[i], ys[j], xs[i + 1], ys[j + 1]))) {
        throw std::runtime_error("clipped grid box");
      }
      frPoint center;
      block.getGCellCenter({i, j}, center);
      if (!(center == frPoint((xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2))) {
        throw std::runtime_error("grid center");
      }
    }
  }
  frPoint outside;
  block.getGCellCenter({-1, 4}, outside);
  if (!(outside == frPoint(-5, 45))) {
    throw std::runtime_error("centers outside the grid must extrapolate");
  }
  for (auto &pattern: patterns) {
    pattern.setCount(1);
  }
  block.getGCellBox({0, 0}, box);
  if (!(box == frBox(-3, 5, 31, 38))) {
    throw std::runtime_error("single cell must cover the die");
  }
}
