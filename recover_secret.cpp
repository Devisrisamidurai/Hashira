// recover_secret.cpp
// Compile: g++ -std=c++17 recover_secret.cpp -o recover_secret
// Requires: nlohmann/json single-header and Boost.Multiprecision (header-only).
//
// Example run:
//   cat input.json | ./recover_secret
//
// input.json is the JSON you provided.

#include <bits/stdc++.h>
#include <boost/multiprecision/cpp_int.hpp>
#include "json.hpp" // nlohmann/json.hpp (https://github.com/nlohmann/json single header)

using json = nlohmann::json;
using boost::multiprecision::cpp_int;
using namespace std;

// Simple fraction with arbitrary-size integers
struct Frac {
    cpp_int num, den; // num/den, den>0
    Frac(cpp_int n = 0, cpp_int d = 1) {
        if (d == 0) throw runtime_error("zero denominator");
        if (d < 0) { n = -n; d = -d; }
        num = n; den = d; normalize();
    }
    static cpp_int abs_cpp(const cpp_int &x){ return x < 0 ? -x : x; }
    static cpp_int gcd_cpp(cpp_int a, cpp_int b) {
        a = abs_cpp(a); b = abs_cpp(b);
        while (b != 0) {
            cpp_int r = a % b;
            a = b; b = r;
        }
        return a;
    }
    void normalize() {
        if (num == 0) { den = 1; return; }
        cpp_int g = gcd_cpp(num, den);
        num /= g; den /= g;
        if (den < 0) { den = -den; num = -num; }
    }
    Frac operator+(const Frac &o) const { return Frac(num*o.den + o.num*den, den*o.den); }
    Frac operator-(const Frac &o) const { return Frac(num*o.den - o.num*den, den*o.den); }
    Frac operator*(const Frac &o) const { return Frac(num*o.num, den*o.den); }
    Frac operator/(const Frac &o) const { if (o.num==0) throw runtime_error("div by zero"); return Frac(num*o.den, den*o.num); }
    bool operator==(const Frac &o) const { return num==o.num && den==o.den; }
    string str() const {
        std::ostringstream os;
        os << num << "/" << den;
        return os.str();
    }
};

// parse integer string `val` in base `b` into cpp_int
cpp_int parse_in_base(const string &val, int b) {
    cpp_int res = 0;
    for (char ch : val) {
        int digit;
        if (ch >= '0' && ch <= '9') digit = ch - '0';
        else if (ch >= 'A' && ch <= 'Z') digit = 10 + (ch - 'A');
        else if (ch >= 'a' && ch <= 'z') digit = 10 + (ch - 'a');
        else throw runtime_error("invalid digit char");
        if (digit >= b) throw runtime_error("digit >= base");
        res = res * b + digit;
    }
    return res;
}

// Solve KxK linear system Ax = b with Fraction arithmetic (Gaussian elimination).
vector<Frac> solve_linear_system(vector<vector<Frac>> A, vector<Frac> b) {
    int n = (int)A.size();
    for (int i=0;i<n;i++) A[i].push_back(b[i]); // augmented

    int row=0;
    for (int col=0; col<n && row<n; ++col) {
        // find pivot
        int sel = row;
        for (int i=row; i<n; ++i) {
            if (!(A[i][col].num == 0)) { sel = i; break; }
        }
        if (A[sel][col].num == 0) continue; // no pivot in this column
        swap(A[sel], A[row]);
        // normalize pivot row
        Frac inv = Frac(1) / A[row][col];
        for (int j=col; j<=n; ++j) A[row][j] = A[row][j] * inv;
        // eliminate other rows
        for (int i=0;i<n;i++) if (i!=row) {
            Frac factor = A[i][col];
            for (int j=col;j<=n;j++) A[i][j] = A[i][j] - factor * A[row][j];
        }
        row++;
    }

    // extract solution (if full rank)
    vector<Frac> x(n, Frac(0));
    for (int i=0;i<n;i++) {
        bool allZero = true; int pivotCol = -1;
        for (int j=0; j<n; ++j) {
            if (!(A[i][j].num == 0)) { allZero = false; pivotCol = j; break; }
        }
        if (allZero) continue;
        x[pivotCol] = A[i][n];
    }
    return x;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string in;
    {
        std::ostringstream ss;
        string line;
        while (getline(cin, line)) { ss << line << '\n'; }
        in = ss.str();
    }
    if (in.find_first_not_of(" \t\r\n") == string::npos) {
        cerr << "No input provided.\n";
        return 1;
    }

    json j = json::parse(in);

    int n = j["keys"]["n"];
    int k = j["keys"]["k"];
    if (k < 1) { cerr<<"invalid k\n"; return 1; }

    // collect shares: map key-string -> (x, y)
    vector<pair<cpp_int, cpp_int>> shares;
    for (auto it = j.begin(); it != j.end(); ++it) {
        string key = it.key();
        if (key == "keys") continue;
        // Each entry: "base" and "value"
        try {
            int x_dec = stoi(key);
            string base_s = it.value().at("base").get<string>();
            string val_s  = it.value().at("value").get<string>();
            int base = stoi(base_s);
            cpp_int y = parse_in_base(val_s, base);
            shares.emplace_back(cpp_int(x_dec), y);
        } catch (std::exception &e) {
            cerr << "error parsing entry " << key << " : " << e.what() << "\n";
            return 1;
        }
    }

    // sort shares by x for deterministic output
    sort(shares.begin(), shares.end(), [](auto &a, auto &b){ return a.first < b.first; });

    // degree = k-1
    int deg = k - 1;
    if (deg != 2) {
        // general code handles any k, but for output clarity we handle general solve below
    }

    int S = (int)shares.size();
    if (S < k) {
        cerr << "not enough shares\n";
        return 1;
    }

    // We'll find candidate polynomial coefficients by enumerating all K-subsets,
    // solving the KxK Vandermonde system, then picking the candidate with maximum support.

    map<string, set<int>> candidate_support; // key -> set of indices that fit
    map<string, vector<Frac>> candidate_coeffs;

    // helper: build and solve Vandermonde for a given subset of indices
    auto build_and_solve = [&](const vector<int> &idxs)->pair<bool, vector<Frac>> {
        int m = (int)idxs.size();
        vector<vector<Frac>> A(m, vector<Frac>(m));
        vector<Frac> bvec(m);
        for (int r=0;r<m;r++) {
            cpp_int x = shares[idxs[r]].first;
            cpp_int powx = 1;
            // we want polynomial: a_d x^d + ... + a1 x + c  (constant term last)
            // We'll arrange columns as x^d, x^{d-1}, ..., x, 1  (degree m-1)
            vector<cpp_int> xpows(m);
            for (int col=0; col<m; ++col) {
                int pwr = m - 1 - col;
                cpp_int v = 1;
                for (int t=0;t<pwr;t++) v *= x;
                xpows[col] = v;
            }
            for (int col=0; col<m; ++col) {
                A[r][col] = Frac(xpows[col], 1);
            }
            bvec[r] = Frac(shares[idxs[r]].second, 1);
        }
        try {
            vector<Frac> sol = solve_linear_system(A, bvec);
            return {true, sol};
        } catch(...) {
            return {false, {}};
        }
    };

    // enumerate k-subsets
    vector<int> comb;
    function<void(int,int)> gen = [&](int start, int left) {
        if (left == 0) {
            auto [ok, coeffs] = build_and_solve(comb);
            if (!ok) return;
            // Evaluate on all shares and compute support
            set<int> support;
            for (int i=0;i<S;i++) {
                // compute poly value at x_i
                Frac val(0,1);
                cpp_int x = shares[i].first;
                // coeffs vector has length k, order matches columns: x^{k-1}, x^{k-2},...,1
                for (int c=0;c< (int)coeffs.size(); ++c) {
                    // multiply coeffs[c] * x^{(k-1-c)}
                    cpp_int xp = 1;
                    int pwr = (int)coeffs.size() - 1 - c;
                    for (int t=0;t<pwr;t++) xp *= x;
                    Frac term = coeffs[c] * Frac(xp, 1);
                    val = val + term;
                }
                // compare val to shares[i].second
                Frac target(shares[i].second, 1);
                if (val == target) support.insert(i);
            }

            // create key string for coeffs
            std::ostringstream kstr;
            for (auto &f: coeffs) {
                kstr << f.num << "/" << f.den << "|";
            }
            string key = kstr.str();
            // if candidate seen before, union supports
            if (candidate_support.count(key) == 0) {
                candidate_support[key] = support;
                candidate_coeffs[key] = coeffs;
            } else {
                for (int idx: support) candidate_support[key].insert(idx);
            }
            return;
        }
        for (int i=start; i <= S - left; ++i) {
            comb.push_back(i);
            gen(i+1, left-1);
            comb.pop_back();
        }
    };

    gen(0, k);

    // choose best candidate(s)
    int best_support = -1;
    string best_key;
    for (auto &kv : candidate_support) {
        int s = (int)kv.second.size();
        if (s > best_support) {
            best_support = s;
            best_key = kv.first;
        }
    }
    if (best_support < k) {
        cerr << "No consistent polynomial found with support >= k\n";
        return 1;
    }

    // extract coefficients and honest/faulty shares
    vector<Frac> best_coeffs = candidate_coeffs[best_key];
    set<int> honest_idx = candidate_support[best_key];
    vector<pair<cpp_int, cpp_int>> honest, faulty;
    for (int i=0;i<S;i++) {
        if (honest_idx.count(i)) honest.push_back(shares[i]);
        else faulty.push_back(shares[i]);
    }

    // secret is constant term: that's last coeff in our ordering
    Frac secret_frac = best_coeffs.back();
    // Expect denominator to divide numerator for integral constant; but print as fraction if not integer.
    cout << "Recovered polynomial coefficients (highest degree -> constant):\n";
    for (size_t i=0;i<best_coeffs.size(); ++i) {
        cout << "  coeff[" << i << "] = " << best_coeffs[i].str() << "\n";
    }
    cout << "\n";
    cout << "Secret (constant term c = f(0)) = " << secret_frac.str() << "\n\n";

    cout << "Honest shares (" << honest.size() << "):\n";
    for (auto &pr : honest) {
        cout << "  x=" << pr.first << " , y=" << pr.second << "\n";
    }
    cout << "\nFaulty shares (" << faulty.size() << "):\n";
    for (auto &pr : faulty) {
        cout << "  x=" << pr.first << " , y=" << pr.second << "\n";
    }
    cout << "\nAll unlocking subsets of size k=" << k << " from honest shares:\n";
    vector<int> honest_positions(honest.size());
    iota(honest_positions.begin(), honest_positions.end(), 0);

    // produce combinations of indices into honest vector
    function<void(int,int,vector<int>&)> genHon = [&](int start, int left, vector<int> &cur) {
        if (left == 0) {
            cout << " [";
            for (size_t ii=0; ii<cur.size(); ++ii) {
                auto p = honest[cur[ii]];
                cout << "(" << p.first << "," << p.second << ")";
                if (ii+1 < cur.size()) cout << ", ";
            }
            cout << "]\n";
            return;
        }
        for (int i=start; i <= (int)honest_positions.size() - left; ++i) {
            cur.push_back(i);
            genHon(i+1, left-1, cur);
            cur.pop_back();
        }
    };

    vector<int> cur;
    if ((int)honest.size() >= k) genHon(0, k, cur);
    else cout << "  (not enough honest shares to form unlocking subset)\n";

    return 0;
}
