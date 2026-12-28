#pragma once
#ifndef EMBER_VERSION
#define EMBER_VERSION 0.1.3
#endif
#define EMBER_STRING_IMPL(x) #x
#define EMBER_STRING(x) EMBER_STRING_IMPL(x)
namespace pocketforge {
inline constexpr char ember_version[] = EMBER_STRING(EMBER_VERSION);
}
