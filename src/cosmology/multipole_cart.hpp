#pragma once
#include "zero.hpp"
#include <optional>

/*
  Cartesian multipole expansions of arbitrary order.

  Conventions:

  Exterior multipoles (matter tree)

    A mass distribution around the expansion centre is written as a sum of derivatives of the delta distribution,

      rho(x) = sum_n Q^(n)_{i_1...i_n} d_{i_1} ... d_{i_n} delta(x),   Q^(n) = sum_p q_p (-a_p)^{(x)n} / n!,

    where m_p and a_p are the masses and positions of the particles and q_p = -m_p. Since d^n (1/r) is traceless,
    only the traceless part of Q^(n) contributes to the potential. Stored is

      M^(n) = (2n-1)!! traceless(Q^(n)),

    and the potential outside the distribution is

      Phi(r) = sum_n Q^(n) . d^n (1/r) = sum_n (-1)^n M^(n) . r^{(x)n} / r^{2n+1}.

  Local expansions (force tree)

      Phi(x) = sum_n L^(n) . (-x)^{(x)n},   F = -grad Phi.

  Storage

    A symmetric tensor of rank n is stored by its (n+1)(n+2)/2 distinct components, one per exponent vector e
    with e[0]+e[1]+e[2] = n (see multipole_index). Both M^(n) and L^(n) are traceless. Only the 2n+1 components
    with e[0] <= 1 are linearly independent; the other ones follow from the trace condition
      X_{e} = -X_{e - 2e_x + 2e_y} - X_{e - 2e_x + 2e_z}.

  All tables below are calculated on the CPU when the kernels are created. If the shift vectors are CPU values (as
  in shift_ext, shift_loc and makelocal in the tree code), all geometry factors are folded into one constant per
  multiply-add, and only the independent components of the input tensors are used.
*/

template<typename T>
T factorial(T x)
{
    assert(x >= 0);
    if (x == 0)
    {
        return 1;
    }
    else
    {
        return x * factorial(x - 1);
    }
}

template<typename T>
T factorial2(T x)
{
    assert(x >= -1);
    if (x == -1)
    {
        return 1;
    }
    else
    {
        return x * factorial2(x - 2);
    }
}

template<typename... T>
struct multipole;

template<>
struct multipole<>
{
    static constexpr int order = -1;
    template<int N>
    using get_t = void;

    static multipole zero()
    {
        return {};
    }
    template<typename shift_t, typename mass_t>
    static multipole from_particle(Vector<shift_t, 3>, mass_t)
    {
        return {};
    }
    multipole& operator+=(const multipole&)
    {
        return *this;
    }
    template<typename scale_t>
    multipole scale_ext(scale_t) const
    {
        return {};
    }
    template<typename scale_t>
    multipole scale_loc(scale_t) const
    {
        return {};
    }
    multipole rot(Tint = 1) const
    {
        return {};
    }
    template<typename shift_t>
    multipole shift_ext(Vector<shift_t, 3>) const
    {
        return {};
    }
    template<typename shift_t>
    multipole shift_loc(Vector<shift_t, 3>) const
    {
        return {};
    }
};

// multipole_t<N, Tlow, Thigh, nhigh>: multipole of order N with type Tlow for the orders below nhigh and type Thigh
// for the orders from nhigh to N. Example: multipole_t<4, float, bfloat16, 2> is
// multipole<bfloat16, bfloat16, bfloat16, float, float>.
template<int n, int N, typename Tlow, typename Thigh, int nhigh, typename... TT>
struct make_multipole
{
    using type = typename conditional_t<
        (n > N),
        type_identity<multipole<TT...>>,
        make_multipole<n + 1, N, Tlow, Thigh, nhigh, conditional_t<(n >= nhigh), Thigh, Tlow>, TT...>>::type;
};

template<int N, typename Tlow, typename Thigh = Tlow, int nhigh = N + 1>
using multipole_t = typename make_multipole<0, N, Tlow, Thigh, nhigh>::type;

template<unsigned order>
struct multipole_index
{
    static constexpr unsigned int index_order = order;

    Tint pos;
    array<Tint, 3> e;
    array<Tint, order> i;
    Tint factor;

    static array<Tint, pow<order, 1>(3)> indexmap;
    static const vector<multipole_index> indices;

    template<typename U>
    U prod(const Vector<U, 3>& v) const
    {
        return pow(v[0], e[0]) * pow(v[1], e[1]) * pow(v[2], e[2]);
    }

    friend ostream& operator<<(ostream& s, const multipole_index& i)
    {
        return s << "[pos=" << i.pos << ", e=" << i.e << ", i=" << i.i << ", factor=" << i.factor << "]";
    }
};

namespace multipole_cart_detail
{
using exponent_t = array<Tint, 3>;

template<int B, int E, typename FUNC>
void static_for(FUNC&& func)
{
    if constexpr (B < E)
    {
        func(integral_constant<int, B>());
        static_for<B + 1, E>(func);
    }
}

// n!! for n >= -1 (with 0!! = (-1)!! = 1)
inline double double_factorial(int n)
{
    return (n <= 0 ? 1.0 : n * double_factorial(n - 2));
}

inline double exponent_factorial(const exponent_t& e)
{
    return factorial<double>(e[0]) * factorial<double>(e[1]) * factorial<double>(e[2]);
}

// Shift vectors are converted to double if they are CPU values, so that all constant factors can be combined on the
// CPU. GPU values are used as they are.
template<typename shift_t>
using weight_t = conditional_t<is_gpu_type<shift_t>::value, shift_t, double>;

template<typename shift_t>
Vector<weight_t<shift_t>, 3> to_weight(const Vector<shift_t, 3>& a)
{
    if constexpr (is_gpu_type<shift_t>::value)
    {
        return a;
    }
    else
    {
        return { static_cast<double>(a[0]), static_cast<double>(a[1]), static_cast<double>(a[2]) };
    }
}

template<typename W>
bool is_known_zero(const W& w)
{
    if constexpr (is_gpu_type<W>::value)
    {
        return false;
    }
    else
    {
        return w == 0;
    }
}

// The monomials x^e of degree n, in the same order as the components of the multipole tensors.
template<unsigned n>
struct monomials
{
    vector<exponent_t> e;        // exponents, by storage position
    vector<double> multiplicity; // n! / e!, the number of index tuples (i_1...i_n) belonging to e
    vector<Tint> independent;    // positions with e[0] <= 1
    vector<Tint> dependent;      // positions with e[0] >= 2, sorted by e[0]
    vector<Tint> posmap;

    size_t size() const
    {
        return e.size();
    }

    Tint pos(const exponent_t& x) const
    {
        assert(x[0] >= 0 && x[1] >= 0 && x[2] >= 0 && x[0] + x[1] + x[2] == (Tint)n);
        return posmap[x[0] * (n + 1) + x[1]];
    }

    static const monomials& get()
    {
        static const monomials ret = []() {
            monomials ret;
            ret.posmap.assign((n + 1) * (n + 1), -1);
            for (auto& i : multipole_index<n>::indices)
            {
                assert(i.pos == (Tint)ret.e.size());
                ret.e.push_back(i.e);
                ret.multiplicity.push_back(factorial<double>(n) / exponent_factorial(i.e));
                ret.posmap[i.e[0] * (n + 1) + i.e[1]] = i.pos;
                if (i.e[0] <= 1)
                {
                    ret.independent.push_back(i.pos);
                }
            }
            for (Tint ex = 2; ex <= (Tint)n; ++ex)
            {
                for (auto& i : multipole_index<n>::indices)
                {
                    if (i.e[0] == ex)
                    {
                        ret.dependent.push_back(i.pos);
                    }
                }
            }
            assert(ret.independent.size() == 2 * n + 1);
            return ret;
        }();
        return ret;
    }
};

// Rewrites the weights w of a linear form sum_p w[p] X[p] on traceless tensors X of rank n, such that only the
// independent components of X are used.
template<unsigned n, typename W>
void reduce_weights(vector<W>& w)
{
    const auto& t = monomials<n>::get();
    for (auto p = t.dependent.rbegin(); p != t.dependent.rend(); ++p)
    {
        const exponent_t& e = t.e[*p];
        if (!is_known_zero(w[*p]))
        {
            w[t.pos({ e[0] - 2, e[1] + 2, e[2] })] -= w[*p];
            w[t.pos({ e[0] - 2, e[1], e[2] + 2 })] -= w[*p];
            w[*p] = 0;
        }
    }
}

// Calculates the dependent components of a traceless tensor of rank n from the independent ones.
template<unsigned n, typename V>
void complete_traceless(V& X)
{
    const auto& t = monomials<n>::get();
    for (Tint p : t.dependent)
    {
        const exponent_t& e = t.e[p];
        X[p] = -X[t.pos({ e[0] - 2, e[1] + 2, e[2] })] - X[t.pos({ e[0] - 2, e[1], e[2] + 2 })];
    }
}

// Same for components that may be missing (known to be zero).
template<unsigned n, typename R>
void complete_traceless(vector<optional<R>>& X)
{
    const auto& t = monomials<n>::get();
    for (Tint p : t.dependent)
    {
        const exponent_t& e = t.e[p];
        const auto& a = X[t.pos({ e[0] - 2, e[1] + 2, e[2] })];
        const auto& b = X[t.pos({ e[0] - 2, e[1], e[2] + 2 })];
        if (a && b)
        {
            X[p] = -*a - *b;
        }
        else if (a)
        {
            X[p] = -*a;
        }
        else if (b)
        {
            X[p] = -*b;
        }
    }
}

// sum_p w[p] X[p], skipping weights that are known to be zero. Returns nothing if all weights are zero.
template<typename R, typename W, typename V>
optional<R> contract(const vector<W>& w, const V& X)
{
    optional<R> ret;
    for (size_t p = 0; p < w.size(); ++p)
    {
        if (!is_known_zero(w[p]))
        {
            R term = static_cast<R>(w[p]) * static_cast<R>(X[p]);
            if (ret)
            {
                *ret += term;
            }
            else
            {
                ret = term;
            }
        }
    }
    return ret;
}

// Traceless projection of symmetric tensors of rank n: traceless(T)[d] = sum_g P[d][g] * T[g], as a sparse matrix.
//
// For the polynomial p(x) = T . x^{(x)n}, the traceless part corresponds to the harmonic part
//   h = sum_k c_k |x|^{2k} Laplace^k p,   c_k = (-1)^k (2n-2k-1)!! / ((2n-1)!! (2k)!!).
template<unsigned n>
const vector<vector<pair<Tint, double>>>& traceless_projector()
{
    static const vector<vector<pair<Tint, double>>> ret = []() {
        using poly_t = map<exponent_t, double>;
        const auto& t = monomials<n>::get();

        auto laplace = [](const poly_t& p) {
            poly_t ret;
            for (auto& [e, v] : p)
            {
                for (int k = 0; k < 3; ++k)
                {
                    if (e[k] >= 2)
                    {
                        exponent_t e2 = e;
                        e2[k] -= 2;
                        ret[e2] += v * e[k] * (e[k] - 1);
                    }
                }
            }
            return ret;
        };
        auto mul_r2 = [](const poly_t& p) {
            poly_t ret;
            for (auto& [e, v] : p)
            {
                for (int k = 0; k < 3; ++k)
                {
                    exponent_t e2 = e;
                    e2[k] += 2;
                    ret[e2] += v;
                }
            }
            return ret;
        };

        vector<vector<double>> H(t.size(), vector<double>(t.size(), 0.0));
        for (size_t g = 0; g < t.size(); ++g)
        {
            poly_t lap = { { t.e[g], 1.0 } };
            for (unsigned k = 0; 2 * k <= n; ++k)
            {
                if (k > 0)
                {
                    lap = laplace(lap);
                }
                double c = (k % 2 ? -1.0 : 1.0) * double_factorial(int(2 * n) - int(2 * k) - 1)
                           / (double_factorial(int(2 * n) - 1) * double_factorial(int(2 * k)));
                poly_t q = lap;
                for (unsigned l = 0; l < k; ++l)
                {
                    q = mul_r2(q);
                }
                for (auto& [e, v] : q)
                {
                    H[t.pos(e)][g] += c * v;
                }
            }
        }

        vector<vector<pair<Tint, double>>> ret(t.size());
        for (size_t d = 0; d < t.size(); ++d)
        {
            for (size_t g = 0; g < t.size(); ++g)
            {
                if (H[d][g] != 0)
                {
                    ret[d].push_back({ g, H[d][g] * exponent_factorial(t.e[d]) / exponent_factorial(t.e[g]) });
                }
            }
        }
        return ret;
    }();
    return ret;
}

// All monomials b^e with degree 0 to N. ret[k][p] = b^e for e = monomials<k>::get().e[p].
template<unsigned N, typename W>
vector<vector<W>> make_monomials(const Vector<W, 3>& b)
{
    vector<vector<W>> ret(N + 1);
    ret[0] = { static_cast<W>(1) };
    static_for<1, N + 1>([&](auto kc) {
        constexpr unsigned k = decltype(kc)::value;
        const auto& t = monomials<k>::get();
        const auto& tprev = monomials<k - 1>::get();
        for (size_t p = 0; p < t.size(); ++p)
        {
            exponent_t e = t.e[p];
            int dir = (e[0] > 0 ? 0 : (e[1] > 0 ? 1 : 2));
            --e[dir];
            if (k == 1)
            {
                ret[k].push_back(b[dir]);
            }
            else
            {
                ret[k].push_back(ret[k - 1][tprev.pos(e)] * b[dir]);
            }
        }
    });
    return ret;
}

// Taylor coefficients of 1/|t+h| in h: 1/|t+h| = sum_e ret[|e|][pos(e)] h^e, for degrees 0 to N.
//
// They follow from the recurrence
//   n |t|^2 a_e = -(2n-1) sum_i t_i a_{e-e_i} - (n-1) sum_i a_{e-2e_i},   a_0 = 1/|t|.
// The derivatives are d^e (1/r)(t) = e! a_e.
template<unsigned N, typename W>
vector<vector<W>> inverse_distance_taylor(const Vector<W, 3>& t)
{
    using std::sqrt;
    vector<vector<W>> ret(N + 1);
    const W r2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
    const W inv_r2 = 1 / r2;
    ret[0] = { 1 / sqrt(r2) };
    static_for<1, N + 1>([&](auto nc) {
        constexpr unsigned n = decltype(nc)::value;
        const auto& tn = monomials<n>::get();
        const auto& t1 = monomials<n - 1>::get();
        for (size_t p = 0; p < tn.size(); ++p)
        {
            const exponent_t& e = tn.e[p];
            optional<W> s1;
            optional<W> s2;
            for (int i = 0; i < 3; ++i)
            {
                if (e[i] >= 1)
                {
                    exponent_t e1 = e;
                    --e1[i];
                    W v = t[i] * ret[n - 1][t1.pos(e1)];
                    s1 = (s1 ? *s1 + v : v);
                }
                if constexpr (n >= 2)
                {
                    if (e[i] >= 2)
                    {
                        exponent_t e2 = e;
                        e2[i] -= 2;
                        W v = ret[n - 2][monomials<n - 2>::get().pos(e2)];
                        s2 = (s2 ? *s2 + v : v);
                    }
                }
            }
            W sum = static_cast<W>(2.0 * n - 1) * *s1;
            if (s2)
            {
                sum += static_cast<W>(n - 1.0) * *s2;
            }
            ret[n].push_back(sum * (inv_r2 * static_cast<W>(-1.0 / n)));
        }
    });
    return ret;
}
}

template<typename T, typename... TPREV>
struct alignas(sizeof...(TPREV) == MULTIPOLE_ORDER ? multipole_alignment : 0) multipole<T, TPREV...>
    : public multipole<TPREV...>
{
    using prev_t = multipole<TPREV...>;
    static constexpr int order = prev_t::order + 1;
    using index_t = multipole_index<order>;
    static const vector<index_t>& indices()
    {
        return index_t::indices;
    }

    template<int N>
    using get_t = typename conditional<N == order, multipole, typename prev_t::template get_t<N>>::type;

    using value_type = T;

    prev_t& prev()
    {
        return *this;
    }
    const prev_t& prev() const
    {
        return *this;
    }

    template<int N>
    get_t<N>& get()
    {
        return *this;
    }
    template<int N>
    const get_t<N>& get() const
    {
        return *this;
    }

    Tuint get_index(array<Tint, order> indices) const
    {
        Tuint index = 0;
        for (unsigned int i = 0; i < order; ++i)
        {
            index = index * 3 + indices[i];
        }
        return index;
    }

    const T coeff(array<Tint, order> indices) const
    {
        return A[index_t::indexmap[get_index(indices)]];
    }

    Vector<T, (order + 1) * (order + 2) / 2> A;

    T& operator[](index_t i)
    {
        return A[i.pos];
    }
    const T& operator[](index_t i) const
    {
        return A[i.pos];
    }

    multipole rot(Tint step = 1) const
    {
        if (step < 0)
            return rot(step + 3);
        if (step == 0)
            return *this;

        multipole ret;
        ret.prev() = prev().rot();

        for (auto& i : indices())
        {
            array<Tint, order> io = i.i;
            for (auto& o : io)
            {
                o = (o + 1) % 3;
            }
            ret[i] = this->coeff(io);
        }
        return ret.rot(step - 1);
    }

    multipole() = default;

    multipole& operator+=(const multipole& b)
    {
        prev() += b.prev();
        A += b.A;
        return *this;
    }

    template<typename scale_t>
    multipole scale_ext(scale_t s) const
    {
        multipole ret;
        ret.prev() = prev().scale_ext(s);
        ret.A = A * static_cast<T>(pow<order, 1>(s));
        return ret;
    }

    template<typename scale_t>
    multipole scale_loc(scale_t s) const
    {
        multipole ret;
        ret.prev() = prev().scale_loc(s);
        ret.A = A * static_cast<T>(pow<-order - 1, 1>(s));
        return ret;
    }

    /*
      Moves the expansion centre of an exterior multipole by b (M2M).

        M'^(m) = (2m-1)!! traceless( sum_{n<=m} M^(n) / (2n-1)!! (x) b^{(x)(m-n)} / (m-n)! )
     */
    template<typename shift_t>
    multipole shift_ext(Vector<shift_t, 3> b) const
    {
        using namespace multipole_cart_detail;
        using W = weight_t<shift_t>;
        const auto mono = make_monomials<order>(to_weight(b));

        multipole ret = *this;
        static_for<1, order + 1>([&](auto mc) {
            constexpr int m = decltype(mc)::value;
            using Tm = typename get_t<m>::value_type;
            const auto& tm = monomials<m>::get();
            const auto& P = traceless_projector<m>();
            auto& A = ret.template get<m>().A;

            static_for<0, m>([&](auto nc) {
                constexpr int n = decltype(nc)::value;
                const auto& tn = monomials<n>::get();
                const auto& tk = monomials<m - n>::get();
                const double c = double_factorial(2 * m - 1) / double_factorial(2 * n - 1) * factorial<double>(n)
                                 / factorial<double>(m);

                for (Tint d : tm.independent)
                {
                    vector<W> w(tn.size(), static_cast<W>(0));
                    for (auto& [g, proj] : P[d])
                    {
                        const auto& eg = tm.e[g];
                        for (size_t a = 0; a < tn.size(); ++a)
                        {
                            const auto& ea = tn.e[a];
                            if (ea[0] <= eg[0] && ea[1] <= eg[1] && ea[2] <= eg[2])
                            {
                                exponent_t eb = { eg[0] - ea[0], eg[1] - ea[1], eg[2] - ea[2] };
                                double f = c * proj * exponent_factorial(eg)
                                           / (exponent_factorial(ea) * exponent_factorial(eb));
                                w[a] += static_cast<W>(f) * mono[m - n][tk.pos(eb)];
                            }
                        }
                    }
                    reduce_weights<n>(w);
                    if (auto v = contract<Tm>(w, this->template get<n>().A))
                    {
                        A[d] += *v;
                    }
                }
            });
            complete_traceless<m>(A);
        });
        return ret;
    }

    /*
      Moves the expansion centre of a local expansion by s (L2L).

        L'^(k) = sum_{n>=k} binomial(n, k) L^(n) . (-s)^{(x)(n-k)}
     */
    template<typename shift_t>
    multipole shift_loc(Vector<shift_t, 3> s) const
    {
        using namespace multipole_cart_detail;
        using W = weight_t<shift_t>;
        const auto mono = make_monomials<order>(to_weight((-s).eval()));

        multipole ret = *this;
        static_for<0, order>([&](auto kc) {
            constexpr int k = decltype(kc)::value;
            using Tk = typename get_t<k>::value_type;
            const auto& tk = monomials<k>::get();
            auto& A = ret.template get<k>().A;

            static_for<k + 1, order + 1>([&](auto nc) {
                constexpr int n = decltype(nc)::value;
                using Tn = typename get_t<n>::value_type;
                const auto& tn = monomials<n>::get();
                const auto& tg = monomials<n - k>::get();
                const double binom = factorial<double>(n) / (factorial<double>(k) * factorial<double>(n - k));

                for (Tint d : tk.independent)
                {
                    const auto& eb = tk.e[d];
                    vector<W> w(tn.size(), static_cast<W>(0));
                    for (size_t a = 0; a < tn.size(); ++a)
                    {
                        const auto& ea = tn.e[a];
                        if (ea[0] >= eb[0] && ea[1] >= eb[1] && ea[2] >= eb[2])
                        {
                            Tint g = tg.pos({ ea[0] - eb[0], ea[1] - eb[1], ea[2] - eb[2] });
                            w[a] = static_cast<W>(binom * tg.multiplicity[g]) * mono[n - k][g];
                        }
                    }
                    reduce_weights<n>(w);
                    if (auto v = contract<Tn>(w, this->template get<n>().A))
                    {
                        A[d] += static_cast<Tk>(*v);
                    }
                }
            });
            complete_traceless<k>(A);
        });
        return ret;
    }

    /*
      Adds the local expansion of this exterior multipole around the point t (relative to the centre of this
      multipole) to *sum_f32 or *sum_bf16, depending on the type of the multipole components (M2L).
      Only terms with n + m <= order are used.

        L^(m) = (-1)^m / m! sum_n M^(n) / (2n-1)!! . d^{n+m} (1/r) (t)
     */
    template<typename shift_t>
    void makelocal(Vector<shift_t, 3> t, auto* sum_f32, auto* sum_bf16) const
    {
        using namespace multipole_cart_detail;
        using W = weight_t<shift_t>;
        const auto taylor = inverse_distance_taylor<order>(to_weight(t));

        static_for<0, order + 1>([&](auto mc) {
            constexpr int m = decltype(mc)::value;
            const auto& tm = monomials<m>::get();

            static_for<0, order + 1 - m>([&](auto nc) {
                constexpr int n = decltype(nc)::value;
                using Tuse = typename get_t<n>::value_type;
                const auto& tn = monomials<n>::get();
                const auto& tp = monomials<m + n>::get();
                const double c =
                    (m % 2 ? -1.0 : 1.0) / factorial<double>(m) * factorial<double>(n) / double_factorial(2 * n - 1);

                vector<optional<Tuse>> contrib(tm.size());
                for (Tint d : tm.independent)
                {
                    const auto& eb = tm.e[d];
                    vector<W> w(tn.size());
                    for (size_t a = 0; a < tn.size(); ++a)
                    {
                        const auto& ea = tn.e[a];
                        exponent_t eg = { ea[0] + eb[0], ea[1] + eb[1], ea[2] + eb[2] };
                        w[a] = static_cast<W>(c * exponent_factorial(eg) / exponent_factorial(ea))
                               * taylor[m + n][tp.pos(eg)];
                    }
                    reduce_weights<n>(w);
                    contrib[d] = contract<Tuse>(w, this->template get<n>().A);
                }
                complete_traceless<m>(contrib);

                for (size_t p = 0; p < tm.size(); ++p)
                {
                    if (contrib[p])
                    {
                        if constexpr (is_same_v<Tuse, gpu_bfloat16>)
                        {
                            (*sum_bf16).template get<m>().A[p] += *contrib[p];
                        }
                        else
                        {
                            (*sum_f32).template get<m>().A[p] += *contrib[p];
                        }
                    }
                }
            });
        });
    }

    /*
      Exterior multipole of a particle with the given mass at position a (P2M).

        M^(n) = -mass (2n-1)!! / n! traceless((-a)^{(x)n})
     */
    template<typename shift_t, typename mass_t>
    static multipole from_particle(Vector<shift_t, 3> a, mass_t mass)
    {
        using namespace multipole_cart_detail;
        using W = weight_t<shift_t>;
        const auto mono = make_monomials<order>(to_weight((-a).eval()));

        multipole ret;
        ret.template get<0>().A[0] = static_cast<typename get_t<0>::value_type>(-mass);
        static_for<1, order + 1>([&](auto mc) {
            constexpr int m = decltype(mc)::value;
            using Tm = typename get_t<m>::value_type;
            const auto& tm = monomials<m>::get();
            const auto& P = traceless_projector<m>();
            const double c = double_factorial(2 * m - 1) / factorial<double>(m);
            auto& A = ret.template get<m>().A;

            for (Tint d : tm.independent)
            {
                optional<W> s;
                for (auto& [g, proj] : P[d])
                {
                    W v = static_cast<W>(proj * c) * mono[m][g];
                    s = (s ? *s + v : v);
                }
                if constexpr (is_gpu_type<mass_t>::value)
                {
                    A[d] = static_cast<Tm>(*s) * static_cast<Tm>(-mass);
                }
                else
                {
                    A[d] = static_cast<Tm>(*s * static_cast<W>(-static_cast<double>(mass)));
                }
            }
            complete_traceless<m>(A);
        });
        return ret;
    }

    static multipole zero()
    {
        multipole ret;
        static_cast<prev_t&>(ret) = prev_t::zero();
        ret.A.fill(static_cast<T>(0));
        return ret;
    }

#if CALC_POTENTIAL
    template<typename shift_t>
    typename get_t<0>::value_type calc_loc_potential(Vector<shift_t, 3> r) const
    {
        typename get_t<0>::value_type contrib = 0;
        for (auto& i : indices())
        {
            contrib += (*this)[i] * i.factor * (pow(-r[0], i.e[0]) * pow(-r[1], i.e[1]) * pow(-r[2], i.e[2]));
        }

        typename get_t<0>::value_type ret = contrib;
        if constexpr (order >= 1)
        {
            ret += prev().calc_loc_potential(r);
        }

        return ret;
    }
#endif
    template<typename shift_t>
    Vector<typename get_t<0>::value_type, 3> calc_force(Vector<shift_t, 3> r) const
    {
        Vector<typename get_t<0>::value_type, 3> F = { 0, 0, 0 };

        for (auto& i : indices())
        {
            F += (*this)[i] * i.factor
                 * Vector<typename get_t<0>::value_type, 3>{
                       static_cast<typename get_t<0>::value_type>(i.e[0] * pow(-r[0], i.e[0] - 1) * pow(-r[1], i.e[1])
                                                                  * pow(-r[2], i.e[2])),
                       static_cast<typename get_t<0>::value_type>(i.e[1] * pow(-r[0], i.e[0]) * pow(-r[1], i.e[1] - 1)
                                                                  * pow(-r[2], i.e[2])),
                       static_cast<typename get_t<0>::value_type>(i.e[2] * pow(-r[0], i.e[0]) * pow(-r[1], i.e[1])
                                                                  * pow(-r[2], i.e[2] - 1))
                   };
        }

        Vector<typename get_t<0>::value_type, 3> ret = F.template cast<typename get_t<0>::value_type>();
        if constexpr (order >= 1)
        {
            ret += prev().calc_force(r);
        }
        return ret;
    }

    template<typename U, typename... UPREV>
    explicit multipole(const multipole<U, UPREV...>& b)
        : prev_t(static_cast<multipole<TPREV...>>(b.prev()))
        , A(b.A.template cast<T>())
    {
    }

    template<ostream_type STREAM>
    friend STREAM& operator<<(STREAM& s, const multipole& m)
    {
        s << "{";
        if constexpr (order >= 1)
        {
            s << static_cast<const prev_t&>(m) << ", ";
        }
        s << m.A << "}";
        return s;
    }
};

template<unsigned order>
array<Tint, pow<order, 1>(3)> multipole_index<order>::indexmap;

GOOPAX_PREPARE_STRUCT(multipole)

template<unsigned order>
const vector<multipole_index<order>> multipole_index<order>::indices = []() {
    vector<multipole_index<order>> ret((order + 1) * (order + 2) / 2);

    vector<multipole_index> sum;

    for (size_t k = 0; k < pow<order, 1>(size_t(3)); ++k)
    {
        size_t k2 = k;
        array<Tint, 3> cur = { 0, 0, 0 };
        array<Tint, order> indices;
        ranges::fill(indices, 0);
        for (unsigned int l = 0; l < order; ++l)
        {
            indices[l] = k2 % 3;
            ++cur[k2 % 3];
            k2 /= 3;
        }

        Tint ref;
        for (auto& s : sum)
        {
            if (s.e == cur)
            {
                ref = s.pos;
                ++s.factor;
                goto found_it;
            }
        }
        ref = sum.size();
        sum.push_back({ .pos = (int)sum.size(), .e = cur, .i = indices, .factor = 1 });
    found_it:
        indexmap[k] = ref;
    }

    assert(sum.size() == ret.size());

    auto rp = ret.begin();
    for (auto& s : sum)
    {
        *rp++ = s;
    }
    assert(rp == ret.end());
    return ret;
}();
