#include "gr/flute/flute.h"

#include <filesystem>
#include <iterator>
#include <stdexcept>

int main() {
#ifdef __linux__
  const auto openFiles = [] {
    using std::filesystem::directory_iterator;
    return std::distance(directory_iterator("/proc/self/fd"), directory_iterator());
  };
  const auto initialFiles = openFiles();
#endif
  for (int pass = 0; pass < 3; ++pass) {
    flute::readLUT();
    int x[] = {0, 11, 25, 42, 51, 67, 72, 89, 95};
    int y[] = {85, 29, 42, 4, 67, 77, 13, 92, 51};
    const auto tree = flute::flute(9, x, y, 10);
    const auto length = tree.length;
    flute::freetree(tree);
    // Cover replacement of live tables and reload after the router releases them.
    if (pass > 0) {
      flute::releaseLUT();
    }
    if (length != 288) {
      throw std::runtime_error("reloaded FLUTE tree has unexpected wirelength");
    }
#ifdef __linux__
    if (openFiles() != initialFiles) {
      throw std::runtime_error("loading FLUTE tables left file descriptors open");
    }
#endif
  }
}
