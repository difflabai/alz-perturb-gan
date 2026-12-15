// Parse one-based GEO triplets, write a canonical little-endian
// (gene index, cell index, count) uint32 stream for validation.
#include <cstdint>
#include <cstdio>
int main() {
    uint32_t number=0, column=0, prev=0, gene=0;
    unsigned long long triplets=0;
    for (int c=getchar_unlocked(); c!=EOF; c=getchar_unlocked()) {
        if(c>='0' && c<='9') {number=10*number+c-'0';continue;}
        if((c!='\n' && c!='\t') || number==0 || ((c=='\n')!=(column==2))) return 1;
        if(column==0) gene=number;
        if(column==1) {
            if(number<prev || number>799317 || gene>110983) return 2;
            prev=number;
        }
        if(column<2) --number;
        for(unsigned int i=0; i<4; ++i) putchar_unlocked((number>>(8*i)) & 0xff);
        if(++column==3) {column=0;++triplets;}
        number=0;
    }
    return ferror(stdin) || ferror(stdout) || column || number || triplets!=1007419688ULL;
}
