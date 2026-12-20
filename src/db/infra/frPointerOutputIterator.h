/* Append the pointer stored in an indexed (box, pointer) value directly to a
 * caller-owned output range. The output range must outlive the iterator and
 * the indexed query that consumes it.
 */
#ifndef _FR_POINTER_OUTPUT_ITERATOR_H_
#define _FR_POINTER_OUTPUT_ITERATOR_H_

#include <boost/iterator/function_output_iterator.hpp>

namespace fr {
namespace detail {

template <typename OutputRange>
auto makePointerOutputIterator(OutputRange& output) {
  return boost::make_function_output_iterator(
      [&output](const auto& indexedValue) { output.push_back(indexedValue.second); });
}

}  // namespace detail
}  // namespace fr

#endif
