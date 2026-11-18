#pragma once

namespace std {
template<class CharT,class Traits=void>
struct basic_ostream {
};
typedef basic_ostream<char> ostream;
ostream& endl(ostream& os);
ostream& operator<<( ostream&, ostream& (*f)( ostream& ) );
template< class CharT, class Traits > basic_ostream<CharT, Traits>& endl( basic_ostream<CharT, Traits>& os );
template< class CharT, class Traits > basic_ostream<CharT, Traits>& operator<<( basic_ostream<CharT,Traits>& os, const char* c );
#if __cplusplus >= 201103L
template< class CharT, class Traits, class T > basic_ostream<CharT, Traits>& operator<<( basic_ostream<CharT,Traits>&& os, const T& value );
#endif  // __cplusplus >= 201103L
}  // namespace std
