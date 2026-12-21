#include <slop/slop.hpp>

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include <array>
#include <vector>
#include <limits>
#include <tuple>
#include <format>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <numbers>
#include <type_traits>

static constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
static constexpr double INF = std::numeric_limits<double>::infinity();

template < class T,  uint64_t Rank >
struct RankVector {
    using Type = std::vector< typename RankVector<T, Rank - 1>::Type >;
};

template < class T >
struct RankVector< T, 0 > {
    using Type = T;
};

template < class T, uint64_t Rank >
using RankVectorT = typename RankVector<T, Rank>::Type;

template < class T, uint64_t Rank >
consteval std::array< uint64_t, Rank > GetDims( RankVectorT< T, Rank > vecs ) {
    if constexpr ( Rank == 0 ) {
        return std::array<uint64_t, Rank>{};
    } else {
        auto sub = GetDims<T, Rank - 1>(vecs[0]);
        for ( auto sub_ : vecs ) 
            assert(sub == (GetDims<T, Rank - 1>( sub_ )));
        return std::apply([&]( const auto&... rs ) { return std::array{ vecs.size(), rs... }; }, sub);
    }
}

TEST( TestHelper, GetDimsHelper ) {
    static constexpr auto dims1 = GetDims<int, 3>({
        { {{ 0, 1 }}, {{ 1, 5 }} },
        { {{ 0, 1 }}, {{ 1, 5 }} },
        { {{ 0, 1 }}, {{ 1, 5 }} },
        { {{ 0, 1 }}, {{ 1, 5 }} },
        { {{ 0, 1 }}, {{ 1, 5 }} },
        { {{ 0, 1 }}, {{ 1, 5 }} }
    });

    EXPECT_THAT( dims1, ::testing::Pointwise( ::testing::Eq(), std::array{ 6, 2, 2 } ));

    static constexpr auto dims2 = GetDims<double, 2>({
        { 3.0, 3.0, 3.0 },
        { 9.0, 1.0, -3.0 },
        { 3.0, 3.0, 0.0 },
        { -10.0, 2.0, INF },
        { NaN, 2.0, -1.0 },
        { 0.0, NaN, INF },
        { 0.0, 0.0, 0.0 }
    });

    EXPECT_THAT( dims2, ::testing::Pointwise( ::testing::Eq(), std::array{ 7, 3 } ));
}


// IEEE 754 requires + - * / and sqrt to be correctly rounded, so gradients
// built only from those operations must match exactly, bit for bit. This
// includes the sign of zero. NaN payloads are not specified, so any NaN
// matches any NaN.
MATCHER( BitIdentical, "is bit-identical to" ) {
    const double actual = std::get<0>( arg );
    const double expected = std::get<1>( arg );
    if ( std::isnan( actual ) && std::isnan( expected ) ) {
        return true;
    }
    return std::bit_cast<std::uint64_t>( actual ) == std::bit_cast<std::uint64_t>( expected );
}

// For results that go through libm (exp, log, pow) or compare different but
// mathematically equal formulas, which IEEE does not pin down exactly.
inline auto WithinUlps() { return ::testing::NanSensitiveDoubleEq(); }

#define TEST_FUNCTION_GRADS( name_, matcher_, func_, ... ) \
    TEST ( BasicFunction, Test ## name_ ) { \
        static constexpr auto dims = GetDims< double, 3 >(__VA_ARGS__); \
        static constexpr auto arity = std::get<2>(dims); \
        std::vector< std::pair < \
            std::array<double, arity>, \
            std::array<double, arity> \
        > > inputExpected = __VA_ARGS__; \
        for ( const auto& [ input, expected ] : inputExpected ) { \
            auto msg = std::format("Input of {::a}", input); \
            SCOPED_TRACE(msg); \
            auto t = slop::Tape<double>{}; \
            auto vars = std::apply([&] ( const auto&... values ) { return std::array{ t.Var(values)... }; }, input); \
            auto res = std::apply( [&] ( const auto&... values ) { return func_(values...); }, vars ); \
            t.Backward(res); \
            auto grads = std::apply([&] ( const auto&... vars ) { return std::array{ vars.Grad()... }; }, vars); \
            EXPECT_THAT( grads, ::testing::Pointwise( matcher_, expected )); \
        } \
    }

#define TEST_FUNCTION_GRADS_MATCH( name_, matcher_, func_, expectedFunc_, ... ) \
    TEST ( BasicFunction, Test ## name_ ) { \
        static constexpr auto dims = GetDims<double, 2>(__VA_ARGS__); \
        static constexpr auto arity = std::get<1>(dims); \
        std::vector< std::array<double, arity> > inputs = __VA_ARGS__; \
        for ( const auto& input : inputs ) { \
            auto msg = std::format("Input of {::a}", input); \
            SCOPED_TRACE(msg); \
            auto t = slop::Tape<double>{}; \
            auto vars = std::apply([&] ( const auto&... values ) { return std::array{ t.Var(values)... }; }, input); \
            auto res = std::apply( [&] ( const auto&... values ) { return func_(values...); }, vars ); \
            t.Backward(res); \
            auto grads = std::apply([&] ( const auto&... vars ) { return std::array{ vars.Grad()... }; }, vars); \
            auto expected = std::apply([&] (const auto&... values ) { return expectedFunc_( values... ); }, input ); \
            EXPECT_THAT( grads, ::testing::Pointwise( matcher_, expected )); \
        } \
    }


TEST_FUNCTION_GRADS( Plus, BitIdentical(), []( auto a, auto b ) { return a + b; }, {
    { { 3.0,  6.0 }, { 1.0, 1.0 } },
    { { 9.0, -2.0 }, { 1.0, 1.0 } },
    { { 8.0, 2.54 }, { 1.0, 1.0 } },
    { { INF,  NaN }, { 1.0, 1.0 } },
    { { 0.0, -0.0 }, { 1.0, 1.0 } }
})

TEST_FUNCTION_GRADS( Multiply, BitIdentical(), []( auto a, auto b ) { return a * b; }, {
    { { 3.0,  6.0 }, { 6.0, 3.0  } },
    { { 9.0, -2.0 }, { -2.0, 9.0 } },
    { { 8.0, 2.54 }, { 2.54, 8.0 } },
    { { INF,  NaN }, { NaN, INF  } },
    { { -0.0, 5.0 }, { 5.0, -0.0 } },
    { { 0.0, -3.0 }, { -3.0, 0.0 } },
    { { 0.1, 0.2 }, { 0.2, 0.1 } }
})

constexpr auto mse( auto a, auto b, auto c ) {
    auto se = []( auto a, auto b ) {
        return ( a - b ) * ( a - b );
    };
    return (se(a, 3) + se(b, 3) + se(c, 3)) / 3;
}

constexpr auto mseresidual( auto a, auto b, auto c ) {
    auto r = []( auto a, auto b ) {
        return 2 * ( a - b ) / 3;
    };
    return std::array{ r(a, 3), r(b, 3), r(c, 3) }; 
}

TEST_FUNCTION_GRADS_MATCH( MSE, WithinUlps(), mse, mseresidual, {
  { 3.0, 3.0, 3.0 },
  { 9.0, 1.0, -3.0 },
  { 3.0, 3.0, 0.0 },
  { -10.0, 2.0, INF },
  { NaN, 2.0, -1.0 },
  { 0.0, NaN, INF },
  { 0.0, 0.0, 0.0 }
})

// Expected gradients for the remaining operations. Named functions are used
// because braces inside a macro argument do not protect commas.
constexpr auto minusGrad( double, double ) { return std::array{ 1.0, -1.0 }; }
constexpr auto divideGrad( double x, double y ) { return std::array{ 1 / y, -x / ( y * y ) }; }
auto powGrad( double x, double y ) { return std::array{ y * std::pow( x, y - 1 ), std::log( x ) * std::pow( x, y ) }; }
constexpr auto negateGrad( double ) { return std::array{ -1.0 }; }
auto expGrad( double x ) { return std::array{ std::exp( x ) }; }
constexpr auto logGrad( double x ) { return std::array{ 1 / x }; }
auto sqrtGrad( double x ) { return std::array{ 1 / ( 2 * std::sqrt( x ) ) }; }

TEST_FUNCTION_GRADS_MATCH( Minus, BitIdentical(), []( auto a, auto b ) { return a - b; }, minusGrad, {
    { 3.0, 6.0 }, { 9.0, -2.0 }, { INF, NaN }, { -0.0, 0.0 }
})

TEST_FUNCTION_GRADS_MATCH( Divide, BitIdentical(), []( auto a, auto b ) { return a / b; }, divideGrad, {
    { 3.0, 6.0 }, { 9.0, -2.0 }, { 8.0, 2.54 }, { 1.0, 0.0 }, { 0.1, 0.3 }, { -0.0, 7.0 }, { 0.0, -7.0 }
})

TEST_FUNCTION_GRADS_MATCH( Pow, WithinUlps(), []( auto a, auto b ) { return pow( a, b ); }, powGrad, {
    { 3.0, 2.0 }, { 2.0, 0.5 }, { 8.0, -1.5 }, { 1.0, 3.0 }
})

TEST_FUNCTION_GRADS_MATCH( Negate, BitIdentical(), []( auto a ) { return -a; }, negateGrad, {
    { 3.0 }, { -2.0 }, { 0.0 }, { -0.0 }
})

TEST_FUNCTION_GRADS_MATCH( Exp, WithinUlps(), []( auto a ) { return exp( a ); }, expGrad, {
    { 0.0 }, { 1.0 }, { -2.5 }, { 3.7 }
})

TEST_FUNCTION_GRADS_MATCH( Log, WithinUlps(), []( auto a ) { return log( a ); }, logGrad, {
    { 1.0 }, { 0.5 }, { 10.0 }, { 0.0 }
})

TEST_FUNCTION_GRADS_MATCH( Sqrt, BitIdentical(), []( auto a ) { return sqrt( a ); }, sqrtGrad, {
    { 1.0 }, { 4.0 }, { 2.0 }, { 0.25 }, { 0.1 }, { 3.0 }, { 0.0 }, { INF }
})

// Constant on the right-hand side.
TEST_FUNCTION_GRADS( PlusConstRhs, BitIdentical(), []( auto a ) { return a + 2.0; }, { { { 3.0 }, { 1.0 } } })
TEST_FUNCTION_GRADS( MinusConstRhs, BitIdentical(), []( auto a ) { return a - 2.0; }, { { { 3.0 }, { 1.0 } } })
TEST_FUNCTION_GRADS( MultiplyConstRhs, BitIdentical(), []( auto a ) { return a * 2.0; }, { { { 3.0 }, { 2.0 } } })
TEST_FUNCTION_GRADS( DivideConstRhs, BitIdentical(), []( auto a ) { return a / 4.0; }, { { { 3.0 }, { 0.25 } } })
TEST_FUNCTION_GRADS( DivideConstRhsInexact, BitIdentical(), []( auto a ) { return a / 3.0; }, { { { 3.0 }, { 1.0 / 3.0 } } })
TEST_FUNCTION_GRADS( MultiplyConstRhsNegZero, BitIdentical(), []( auto a ) { return a * -0.0; }, { { { 3.0 }, { -0.0 } } })
TEST_FUNCTION_GRADS( PowConstRhs, WithinUlps(), []( auto a ) { return pow( a, 3.0 ); }, { { { 2.0 }, { 12.0 } } })

// Constant on the left-hand side.
TEST_FUNCTION_GRADS( PlusConstLhs, BitIdentical(), []( auto a ) { return 2.0 + a; }, { { { 3.0 }, { 1.0 } } })
TEST_FUNCTION_GRADS( MinusConstLhs, BitIdentical(), []( auto a ) { return 2.0 - a; }, { { { 3.0 }, { -1.0 } } })
TEST_FUNCTION_GRADS( MultiplyConstLhs, BitIdentical(), []( auto a ) { return 2.0 * a; }, { { { 3.0 }, { 2.0 } } })
TEST_FUNCTION_GRADS( DivideConstLhs, BitIdentical(), []( auto a ) { return 8.0 / a; }, { { { 2.0 }, { -2.0 } } })
TEST_FUNCTION_GRADS( PowConstLhs, WithinUlps(), []( auto a ) { return pow( 2.0, a ); }, { { { 3.0 }, { 8.0 * std::numbers::ln2 } } })

TEST( Backward, RepeatedCallsDoNotAccumulate ) {
    auto t = slop::Tape<double>{};
    auto x = t.Var( 3.0 );
    auto y = x * x;
    t.Backward( y );
    t.Backward( y );
    EXPECT_DOUBLE_EQ( x.Grad(), 6.0 );
}

TEST( Backward, DifferentOutputsAreIndependent ) {
    auto t = slop::Tape<double>{};
    auto x = t.Var( 3.0 );
    auto y = x * x;
    auto z = 5.0 * x;
    t.Backward( y );
    EXPECT_DOUBLE_EQ( x.Grad(), 6.0 );
    t.Backward( z );
    EXPECT_DOUBLE_EQ( x.Grad(), 5.0 );
}

TEST( Backward, LaterOpsWithInfinitePartialsAreIgnored ) {
    auto t = slop::Tape<double>{};
    auto x = t.Var( 0.0 );
    auto y = x + 1.0;
    [[maybe_unused]] auto z = log( x ); // partial is 1/0 = inf
    t.Backward( y );
    EXPECT_DOUBLE_EQ( x.Grad(), 1.0 );
}

TEST( Tape, MixingTapesFails ) {
    auto t1 = slop::Tape<double>{};
    auto t2 = slop::Tape<double>{};
    auto x = t1.Var( 1.0 );
    auto y = t2.Var( 2.0 );
    EXPECT_THROW( (void)( x + y ), slop::util::Failure );
}

TEST( Tape, IsNotCopyableOrMovable ) {
    static_assert( !std::is_copy_constructible_v< slop::Tape<double> > );
    static_assert( !std::is_move_constructible_v< slop::Tape<double> > );
}
