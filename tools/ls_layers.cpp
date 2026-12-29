// ls_layers.cpp: which up-facing surfaces lie over every metre of the map, lowest first.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>
#include <thread>
// tri: n x 9 floats, mat: n bytes. Z, M: h x w x K; Z starts as 1e9. Cell i covers x0+i .. x0+i+1, sampled in its middle.
extern "C" __declspec(dllexport) int layers(int64_t n, const float* tri, const uint8_t* mat, int x0, int y0, int w, int h, int K, float minz, float* Z, uint8_t* M) {
    const int T = 8;
    std::vector<std::thread> th;
    for (int t = 0; t < T; t++) th.emplace_back([=] {
        const int r0 = (int)((int64_t)h * t / T), r1 = (int)((int64_t)h * (t + 1) / T);
        for (int64_t i = 0; i < n; i++) {
            const float* a = tri + 9 * i, * b = a + 3, * c = a + 6;
            const double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
            const double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, l = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (nz <= minz * l || l < 1e-9) continue;
            const int ya = std::max(r0, (int)std::ceil(std::min({a[1], b[1], c[1]}) - y0 - .5)), yb = std::min(r1 - 1, (int)std::floor(std::max({a[1], b[1], c[1]}) - y0 - .5));
            if (ya > yb) continue;
            const int xa = std::max(0, (int)std::ceil(std::min({a[0], b[0], c[0]}) - x0 - .5)), xb = std::min(w - 1, (int)std::floor(std::max({a[0], b[0], c[0]}) - x0 - .5));
            for (int y = ya; y <= yb; y++) for (int x = xa; x <= xb; x++) {
                const double px = x0 + x + .5 - a[0], py = y0 + y + .5 - a[1];
                const double p = (px * vy - py * vx) / nz, q = (ux * py - uy * px) / nz;
                if (p < -1e-6 || q < -1e-6 || p + q > 1 + 1e-6) continue;
                const float z = (float)(a[2] + p * uz + q * vz);
                float* zz = Z + ((int64_t)y * w + x) * K; uint8_t* mm = M + ((int64_t)y * w + x) * K;
                int k = 0; while (k < K && zz[k] < z - .25f) k++;
                if (k == K) continue;
                if (zz[k] <= z + .25f) { if (z > zz[k]) { zz[k] = z; mm[k] = mat[i]; } continue; }
                for (int e = K - 1; e > k; e--) zz[e] = zz[e - 1], mm[e] = mm[e - 1];
                zz[k] = z; mm[k] = mat[i];
            }
        }
    });
    for (auto& e : th) e.join();
    return 0;
}
// Sliding lowest (hi = 0) or highest (hi = 1) value in a square of 2r+1 cells.
extern "C" __declspec(dllexport) void window(float* Z, int w, int h, int r, int hi) {
    const float s = hi ? -1.f : 1.f;
    auto line = [r, s](float* a, int n, int st, std::vector<int>& q, std::vector<float>& v) {
        v.resize(n); q.resize(n); int b = 0, e = 0;
        for (int i = 0; i < n; i++) v[i] = a[(int64_t)i * st] * s;
        for (int i = 0, j = 0; i < n; i++) {
            for (; j < n && j <= i + r; j++) { while (e > b && v[q[e - 1]] >= v[j]) e--; q[e++] = j; }
            while (q[b] < i - r) b++;
            a[(int64_t)i * st] = v[q[b]] * s;
        }
    };
    for (int d = 0; d < 2; d++) {
        std::vector<std::thread> th; const int n = d ? w : h;
        for (int t = 0; t < 8; t++) th.emplace_back([&, t] { std::vector<int> q; std::vector<float> v;
            for (int i = n * t / 8; i < n * (t + 1) / 8; i++) d ? line(Z + i, h, w, q, v) : line(Z + (int64_t)i * w, w, 1, q, v); });
        for (auto& e : th) e.join();
    }
}
// For every cell the nearest cell with on != 0 (two sweeps of offsets): dx, dy.
extern "C" __declspec(dllexport) void nearest(const uint8_t* on, int w, int h, int16_t* o) {
    auto D = [](int a, int b) { return (int64_t)a * a + (int64_t)b * b; };
    for (int64_t i = 0; i < (int64_t)w * h; i++) o[2 * i] = o[2 * i + 1] = on[i] ? 0 : 12000;
    auto look = [&](int x, int y, int a, int b) { const int u = x + a, v = y + b; if (u < 0 || v < 0 || u >= w || v >= h) return;
        int16_t* p = o + 2 * ((int64_t)y * w + x), * q = o + 2 * ((int64_t)v * w + u); if (q[0] == 12000) return;
        const int e = q[0] + a, f = q[1] + b; if (p[0] == 12000 || D(e, f) < D(p[0], p[1])) p[0] = (int16_t)e, p[1] = (int16_t)f; };
    for (int y = 0; y < h; y++) { for (int x = 0; x < w; x++) look(x, y, -1, 0), look(x, y, 0, -1), look(x, y, -1, -1), look(x, y, 1, -1); for (int x = w - 1; x >= 0; x--) look(x, y, 1, 0); }
    for (int y = h - 1; y >= 0; y--) { for (int x = w - 1; x >= 0; x--) look(x, y, 1, 0), look(x, y, 0, 1), look(x, y, 1, 1), look(x, y, -1, 1); for (int x = 0; x < w; x++) look(x, y, -1, 0); }
}
