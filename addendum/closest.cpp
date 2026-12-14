// MIT. Exact Euclidean point-to-surface search over complete 2x2 XYZ cells.
// Read a binary array produced by validate.py. No network or output file
// access.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using XYZ = std::array<float, 3>;
struct P {
  double x, y, z;
  P operator-(P b) const { return {x - b.x, y - b.y, z - b.z}; }
  P operator*(double k) const { return {x * k, y * k, z * k}; }
};
static_assert(sizeof(XYZ) == 12);
P as_point(const XYZ &v) { return {v[0], v[1], v[2]}; }
double dot(P a, P b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double norm2(P a) { return dot(a, a); }
P cross(P a, P b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double segment(P p, P a, P b) {
  P u = b - a, v = p - a;
  double s = norm2(u);
  if (s == 0)
    return norm2(v);
  return norm2(v - u * std::clamp(dot(u, v) / s, 0.0, 1.0));
}
double triangle(P p, P a, P b, P c) {
  P u = b - a, v = c - a, w = p - a, n = cross(u, v);
  double area2 = norm2(n);
  if (area2 > 0) {
    double i = dot(cross(w, v), n), j = dot(cross(u, w), n);
    if (i >= 0 && j >= 0 && i + j <= area2) {
      double h = dot(w, n);
      return h * h / area2;
    }
  }
  return std::min({segment(p, a, b), segment(p, b, c), segment(p, c, a)});
}

struct Box {
  XYZ low{INFINITY, INFINITY, INFINITY}, high{-INFINITY, -INFINITY, -INFINITY};
  bool empty() const { return !(low[0] <= high[0]); }
  void include(const XYZ &v) {
    for (int i = 0; i < 3; i++) {
      low[i] = std::min(low[i], v[i]);
      high[i] = std::max(high[i], v[i]);
    }
  }
  void merge(const Box &q) {
    if (!q.empty()) {
      include(q.low);
      include(q.high);
    }
  }
  double lower(const XYZ &p) const {
    if (empty())
      return INFINITY;
    double r = 0;
    for (int i = 0; i < 3; i++) {
      double d = double(p[i]) - std::clamp(p[i], low[i], high[i]);
      r += d * d;
    }
    return r;
  }
};
struct Node {
  Box box;
  int left = -1, right = -1;
  int top = 0, bot = 0, start = 0, end = 0;
};
struct Result {
  double sq = INFINITY;
  int cell = -1;
};
struct Mesh {
  int h, w;
  const std::vector<XYZ> &data;
  std::vector<unsigned char> keep;
  std::vector<Node> nodes;
  bool flip;
  Mesh(int hh, int ww, const std::vector<XYZ> &d, bool other)
      : h(hh), w(ww), data(d), keep(d.size()), flip(other) {
    for (int y = 0; y < h - 1; y++)
      for (int x = 0; x < w - 1; x++) {
        int i = y * w + x;
        keep[i] = data[i][0] != -1 && data[i + 1][0] != -1 &&
                  data[i + w][0] != -1 && data[i + w + 1][0] != -1;
      }
    nodes.reserve(3 * d.size() / 16);
    build(0, h - 1, 0, w - 1);
    if (nodes[0].box.empty())
      throw std::runtime_error("No supported quads");
  }
  int build(int a, int b, int l, int r) {
    int index = int(nodes.size());
    nodes.emplace_back();
    Node z;
    if ((b - a) * (r - l) <= 16) {
      z.top = a;
      z.bot = b;
      z.start = l;
      z.end = r;
      for (int i = a; i < b; i++)
        for (int j = l; j < r; j++) {
          int k = i * w + j;
          if (keep[k])
            for (int t : {k, k + 1, k + w, k + w + 1})
              z.box.include(data[t]);
        }
    } else {
      if (b - a > r - l) {
        int m = (a + b) / 2;
        z.left = build(a, m, l, r);
        z.right = build(m, b, l, r);
      } else {
        int m = (l + r) / 2;
        z.left = build(a, b, l, m);
        z.right = build(a, b, m, r);
      }
      z.box.merge(nodes[z.left].box);
      z.box.merge(nodes[z.right].box);
    }
    nodes[index] = z;
    return index;
  }
  void search(int id, const XYZ &xyz, Result &hit) const {
    const Node &z = nodes[id];
    if (z.left < 0) {
      P point = as_point(xyz);
      for (int y = z.top; y < z.bot; y++)
        for (int x = z.start; x < z.end; x++) {
          int i = y * w + x;
          if (!keep[i])
            continue;
          P a = as_point(data[i]), b = as_point(data[i + 1]),
            c = as_point(data[i + w]), d = as_point(data[i + w + 1]);
          double sq = flip ? std::min(triangle(point, a, b, c),
                                      triangle(point, d, c, b))
                           : std::min(triangle(point, a, b, d),
                                      triangle(point, a, c, d));
          if (sq < hit.sq) {
            hit.sq = sq;
            hit.cell = i;
          }
        }
      return;
    }
    int left = z.left, right = z.right;
    double dl = nodes[left].box.lower(xyz), dr = nodes[right].box.lower(xyz);
    if (dr < dl) {
      std::swap(dl, dr);
      std::swap(left, right);
    }
    if (dl < hit.sq)
      search(left, xyz, hit);
    if (dr < hit.sq)
      search(right, xyz, hit);
  }
};
template <class T> void read(T *p, size_t n) {
  if (!std::cin.read(reinterpret_cast<char *>(p),
                     std::streamsize(n * sizeof(T))))
    throw std::runtime_error("Short binary input");
}
int main() {
  try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    uint64_t hdr[4];
    read(hdr, 4);
    const auto [h, w, n, flip] = hdr;
    if (h < 2 || w < 2 || h > 100000 || w > 100000 || h * w > 40000000 ||
        n > 6000000 || n == 0 || flip > 1)
      throw std::runtime_error("Invalid dimensions or diagonal");
    std::vector<XYZ> surface(h * w);
    read(surface.data(), surface.size());
    for (const auto &v : surface) {
      int miss = 0;
      for (float a : v) {
        if (!std::isfinite(a))
          throw std::runtime_error("Invalid vertex");
        miss += a == -1;
      }
      if (miss != 0 && miss != 3)
        throw std::runtime_error("Partial sentinel");
    }
    Mesh index(int(h), int(w), surface, flip != 0);
    std::vector<XYZ> queries(n);
    read(queries.data(), n);
    if (std::cin.peek() != std::char_traits<char>::eof())
      throw std::runtime_error("Extra coordinates");
    for (const auto &p : queries) {
      for (float a : p)
        if (!std::isfinite(a) || a == -1)
          throw std::runtime_error("Invalid query");
      Result hit;
      index.search(0, p, hit);
      if (hit.cell < 0 || !std::isfinite(hit.sq))
        throw std::runtime_error("Missing closest point");
      double row[2] = {std::sqrt(hit.sq), double(hit.cell)};
      std::cout.write(reinterpret_cast<const char *>(row), sizeof(row));
    }
    return std::cout ? 0 : 2;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
