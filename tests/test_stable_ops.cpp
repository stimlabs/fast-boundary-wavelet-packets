// Self-test for the stable-ABI helper layer in include/stable_ops.hpp.
// Exercises the primitives the migration depends on: sparse construction,
// sparse mm, tensor-list packing (stack), multi-return ops (linalg_qr,
// unique_consecutive), Scalar-arg workarounds (native_norm, add_scalar,
// ne_scalar), SymInt[] packing (repeat), and the enforced invariants
// (STD_TORCH_CHECK guards, which throw std::runtime_error).

#include "stable_ops.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace st = fbwp::stable;
using st::Tensor;

static bool approx(float a, float b, float tol = 1e-4f) { return std::fabs(a - b) < tol; }

static float const* fptr(Tensor const& t) { return static_cast<float const*>(t.data_ptr()); }

template <class F>
static bool throws(F&& fn) {
    try {
        fn();
    } catch (std::runtime_error const&) {
        return true;
    }
    return false;
}

int main() {
    torch::stable::Device cpu(torch::headeronly::DeviceType::CPU);
    using ST = torch::headeronly::ScalarType;

    // --- sparse construction + to_dense (indices/values factories, reshape) ---
    // A (2x3) = [[1,0,2],[0,3,0]]
    Tensor indices = st::reshape(st::tensor(std::vector<int64_t>{0, 0, 1, 0, 2, 1}, cpu),
                                 st::IntArrayRef{2, 3});
    Tensor values = st::tensor(std::vector<double>{1, 2, 3}, ST::Float, cpu);
    Tensor A = st::sparse_coo_tensor(indices, values, st::IntArrayRef{2, 3});
    Tensor Ad = st::to_dense(A);
    float expA[6] = {1, 0, 2, 0, 3, 0};
    assert(Ad.numel() == 6);
    for (int i = 0; i < 6; ++i) assert(approx(fptr(Ad)[i], expA[i]));

    // --- sparse @ dense mm ---  B (3x2) = [[1,4],[2,5],[3,6]]
    Tensor B = st::reshape(st::tensor(std::vector<double>{1, 4, 2, 5, 3, 6}, ST::Float, cpu),
                           st::IntArrayRef{3, 2});
    Tensor C = st::mm(A, B);  // expected [[7,16],[6,15]]
    float expC[4] = {7, 16, 6, 15};
    assert(C.numel() == 4);
    for (int i = 0; i < 4; ++i) assert(approx(fptr(C)[i], expC[i]));

    // --- stack (tensor-list packing) ---
    Tensor r0 = st::tensor(std::vector<double>{1, 2}, ST::Float, cpu);
    Tensor r1 = st::tensor(std::vector<double>{3, 4}, ST::Float, cpu);
    Tensor S = st::stack({r0, r1}, 0);  // [[1,2],[3,4]]
    float expS[4] = {1, 2, 3, 4};
    assert(S.numel() == 4);
    for (int i = 0; i < 4; ++i) assert(approx(fptr(S)[i], expS[i]));

    // --- linalg_qr (two returns): Q @ R reconstructs the input ---
    auto [Q, R] = st::linalg_qr(S);
    Tensor QR = st::mm(Q, R);
    assert(QR.numel() == 4);
    for (int i = 0; i < 4; ++i) assert(approx(fptr(QR)[i], expS[i]));

    // --- native_norm (Scalar arg): ||[3,4]||_2 == 5 ---
    Tensor v = st::tensor(std::vector<double>{3, 4}, ST::Float, cpu);
    Tensor nrm = st::native_norm(v, 2.0);
    assert(approx(fptr(nrm)[0], 5.0f));

    // --- arange (device-built via cumsum; non-unit start/step) ---
    Tensor ar = st::arange(1, 8, 2, ST::Long, cpu);  // [1,3,5,7]
    int64_t const* arp = static_cast<int64_t const*>(ar.data_ptr());
    int64_t expAr[4] = {1, 3, 5, 7};
    assert(ar.numel() == 4);
    for (int i = 0; i < 4; ++i) assert(arp[i] == expAr[i]);

    // --- index_fill_ (0-dim value tensor path) ---
    Tensor z = st::zeros(st::IntArrayRef{4}, ST::Float, cpu);
    Tensor fidx = st::tensor(std::vector<int64_t>{1, 3}, cpu);
    st::index_fill_(z, 0, fidx, 7.0);
    float expZ[4] = {0, 7, 0, 7};
    for (int i = 0; i < 4; ++i) assert(approx(fptr(z)[i], expZ[i]));

    // --- add_scalar (routes around add.Scalar via subtract) ---
    Tensor asc = st::add_scalar(st::tensor(std::vector<int64_t>{1, 2, 3}, cpu), 10.0);
    int64_t const* ascp = static_cast<int64_t const*>(asc.data_ptr());
    for (int i = 0; i < 3; ++i) assert(ascp[i] == 11 + i);

    // --- sparse_add (concat + coalesce) ---
    Tensor da = st::reshape(st::tensor(std::vector<double>{1, 0, 0, 2}, ST::Float, cpu),
                            st::IntArrayRef{2, 2});
    Tensor db = st::reshape(st::tensor(std::vector<double>{0, 3, 4, 0}, ST::Float, cpu),
                            st::IntArrayRef{2, 2});
    Tensor ssum = st::to_dense(st::sparse_add(st::to_sparse(da), st::to_sparse(db)));
    float expSum[4] = {1, 3, 4, 2};
    for (int i = 0; i < 4; ++i) assert(approx(fptr(ssum)[i], expSum[i]));

    // --- sparse_sum (many terms, single coalesce): 2*da + db ---
    Tensor ssum3 = st::to_dense(st::sparse_sum(
        {st::to_sparse(da), st::to_sparse(db), st::to_sparse(da)}));
    float expSum3[4] = {2, 3, 4, 4};
    for (int i = 0; i < 4; ++i) assert(approx(fptr(ssum3)[i], expSum3[i]));

    // --- sub (dense a - b) ---
    Tensor sd_ = st::sub(st::tensor(std::vector<double>{5, 7}, ST::Float, cpu),
                         st::tensor(std::vector<double>{1, 2}, ST::Float, cpu));
    assert(approx(fptr(sd_)[0], 4.0f) && approx(fptr(sd_)[1], 5.0f));

    // --- div (Tensor / Tensor, broadcast 1-element divisor) ---
    Tensor dv = st::div(st::tensor(std::vector<double>{2, 4, 6}, ST::Float, cpu),
                        st::tensor(std::vector<double>{2}, ST::Float, cpu));
    float expDv[3] = {1, 2, 3};
    for (int i = 0; i < 3; ++i) assert(approx(fptr(dv)[i], expDv[i]));

    // --- repeat (SymInt[] arg packed as int list) ---
    Tensor rep = st::repeat(st::tensor(std::vector<double>{1, 2}, ST::Float, cpu),
                            st::IntArrayRef{3});
    float expRep[6] = {1, 2, 1, 2, 1, 2};
    assert(rep.numel() == 6);
    for (int i = 0; i < 6; ++i) assert(approx(fptr(rep)[i], expRep[i]));

    // --- ne_scalar + masked_select (find_boundary_rows pattern) ---
    Tensor counts2 = st::tensor(std::vector<int64_t>{2, 1, 2}, cpu);
    Tensor uniq2 = st::tensor(std::vector<int64_t>{10, 20, 30}, cpu);
    Tensor kept = st::masked_select(uniq2, st::ne_scalar(counts2, 1.0));  // != 1 -> [10,30]
    int64_t const* kp = static_cast<int64_t const*>(kept.data_ptr());
    assert(kept.numel() == 2 && kp[0] == 10 && kp[1] == 30);

    // --- sparse_scale (device-resident 1-element scale tensor) ---
    Tensor three = st::tensor(std::vector<double>{3}, ST::Float, cpu);
    Tensor sc = st::to_dense(st::sparse_scale(st::to_sparse(da), three));  // da=[[1,0],[0,2]]
    float expSc[4] = {3, 0, 0, 6};
    for (int i = 0; i < 4; ++i) assert(approx(fptr(sc)[i], expSc[i]));

    // --- item_double / to_int64_host ---
    assert(approx(static_cast<float>(st::item_double(
        st::tensor(std::vector<double>{3.5}, ST::Float, cpu))), 3.5f));
    auto hostv = st::to_int64_host(st::tensor(std::vector<int64_t>{5, 6, 7}, cpu));
    assert(hostv.size() == 3 && hostv[0] == 5 && hostv[1] == 6 && hostv[2] == 7);

    // --- unique_consecutive (three returns): counts of [1,1,2,3,3] ---
    Tensor seq = st::tensor(std::vector<int64_t>{1, 1, 2, 3, 3}, cpu);
    auto [uniq, inverse, counts] = st::unique_consecutive(seq, false, true);
    int64_t const* cp = static_cast<int64_t const*>(counts.data_ptr());
    int64_t expCounts[3] = {2, 1, 2};
    assert(counts.numel() == 3);
    for (int i = 0; i < 3; ++i) assert(cp[i] == expCounts[i]);

    // --- enforced invariants (STD_TORCH_CHECK -> std::runtime_error) ---
    // item_double requires exactly one element (0 elements would be an OOB read)
    assert(throws([&] {
        st::item_double(st::tensor(std::vector<double>{1, 2}, ST::Float, cpu));
    }));
    // sparse_sum / sparse_add reject shape mismatches
    Tensor small1d = st::to_sparse(st::tensor(std::vector<double>{1, 2}, ST::Float, cpu));
    assert(throws([&] { st::sparse_add(st::to_sparse(da), small1d); }));
    // scalar ops reject a fractional scalar against an integral tensor
    // (aten's Scalar ops promote; truncating would compute something else)
    assert(throws([&] {
        st::ne_scalar(st::tensor(std::vector<int64_t>{1, 2}, cpu), 0.5);
    }));
    // add_scalar rejects dtypes outside the floating/integral sets (bool here)
    Tensor boolmask = st::ne_scalar(st::tensor(std::vector<double>{0, 1}, ST::Float, cpu), 0.0);
    assert(throws([&] { st::add_scalar(boolmask, 1.0); }));

    std::printf("test_stable_ops: all checks passed\n");
    return 0;
}
