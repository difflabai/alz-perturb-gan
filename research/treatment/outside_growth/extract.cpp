// Stream the pinned invitrodb v4.3 SQL dump. No SQL is executed.
// The subdirectory "values" stays closed until predictions are fixed.
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace std;
namespace fs = std::filesystem;

int number(string_view s) {
    int n = 0;
    auto end = s.data() + s.size();
    auto r = from_chars(s.data(), end, n);
    if (r.ec != errc{} || r.ptr == end || *r.ptr != ',')
        throw runtime_error("bad leading key");
    return n;
}

// Skip backslash escapes inside strings. Only projected identifiers,
// numbers and one-character labels are written.
size_t field_end(string_view s, size_t i) {
    if (s.at(i) == '\'') {
        ++i;
        while (s.at(i) != '\'') {
            if (s[i] == '\\') ++i;
            ++i;
        }
        ++i;
        if (s.at(i) != ',' && s[i] != ')') throw runtime_error("bad string");
        return i;
    }
    auto j = s.find_first_of(",)", i);
    if (j == string_view::npos) throw runtime_error("bad number");
    return j;
}

string_view value(string_view s) {
    if (s.find_first_of("\t\n\r\\") != string_view::npos)
        throw runtime_error("escape in projected field");
    return s.front() == '\'' ? s.substr(1, s.size()-2) : s;
}

struct Output {
    ofstream meta, sealed;
    vector<int> ids, observations;
    long kept=0, total=0;

    void open(const fs::path& root, string table, vector<int> a, vector<int> b) {
        ids=a; observations=b;
        meta.exceptions(ios::failbit | ios::badbit);
        meta.open(root/(table+".tsv"));
        if (!b.empty()) {
            sealed.exceptions(ios::failbit | ios::badbit);
            sealed.open(root/"values"/(table+".tsv"));
        }
    }

    void write_row(string_view tuple) {
        string_view fields[10];
        size_t i=0;
        int top=ids.back();
        if (!observations.empty()) top=max(top,observations.back());
        for (int k=0; k<=top; ++k) {
            auto j=field_end(tuple,i);
            fields[k]=tuple.substr(i,j-i);
            if (k<top && tuple[j]!=',') throw runtime_error("short row");
            i=j+1;
        }
        auto project=[&](ofstream& out, const vector<int>& cols) {
            for (size_t p=0; p<cols.size(); ++p)
                out << (p ? "\t":"") << value(fields[cols[p]]);
            out << '\n';
        };
        project(meta,ids);
        if (!observations.empty()) project(sealed,observations);
        ++kept;
    }
};

int main(int argc, char** argv) {
    if (argc!=3) throw runtime_error("extract assays.csv output_dir < dump.sql");
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    fs::path root(argv[2]);
    fs::create_directories(root/"values");
    vector<bool> acids(100000), endpoints(100000);
    ifstream in(argv[1]);
    string line;
    getline(in,line);
    int count=0;
    while (getline(in,line)) {
        auto i=line.find(',')+1;
        endpoints.at(number(string_view(line).substr(i)))=true;
        acids.at(number(string_view(line).substr(line.find(',',i)+1)))=true;
        ++count;
    }
    if (count!=61) throw runtime_error("panel size");
    map<string,Output> data;
    data["mc0"].open(root,"mc0",{0,1,2,3,4,5,6,7,8},{0,9});
    data["mc1"].open(root,"mc1",{0,1,2,3,4},{});
    data["mc2"].open(root,"mc2",{0,1,2,3},{0,4});
    data["mc3"].open(root,"mc3",{0,1,2,3,4,5,8},{0,6,7,9});
    data["mc4"].open(root,"mc4",{0,1,2},{});
    data["mc4_agg"].open(root,"mc4_agg",{0,1,2,3,4,5},{});
    ofstream schema(root/"schema.sql");
    schema << unitbuf;
    map<string,ofstream> reference;
    bool ddl=false;
    string previous;
    long inserts=0;
    while (getline(cin,line)) {
        if (line.rfind("CREATE TABLE ",0)==0) ddl=true;
        if (ddl) {
            schema << line << '\n';
            if (!line.empty() && line.front()==')') ddl=false;
        }
        if (line.rfind("INSERT INTO ",0)!=0) continue;
        ++inserts;
        size_t end=line.find(char(96),13);
        string table=line.substr(13,end-13);
        if (previous!=table) {
            if (data.count(previous)) {
                data.at(previous).meta.close();
                if (data.at(previous).sealed.is_open()) data.at(previous).sealed.close();
            }
            clog << table << " at insert " << inserts << endl;
            previous=table;
        }
        if (!data.count(table)) {
            if (table=="chemical" || table=="sample" || table=="mc2_acid"
                || table=="mc3_aeid" || table=="assay_component_endpoint"
                || table.find("mthd")!=string::npos || table.find("method")!=string::npos) {
                auto& out=reference[table];
                if (!out.is_open()) {
                    out.exceptions(ios::badbit | ios::failbit);
                    out.open(root/(table+".sql"));
                    out << unitbuf;
                }
                out << line << '\n';
            }
            continue;
        }
        Output& out=data.at(table);
        if (line.compare(end,10,"\x60 VALUES (")!=0)
            throw runtime_error("unexpected insert");
        bool third=table=="mc1" || table=="mc2";
        auto& keep=(table=="mc3" || table=="mc4" || table=="mc4_agg" ? endpoints:acids);
        size_t i=end+10;
        while (i<line.size()) {
            size_t col=table=="mc4_agg" ? i:line.find(',',i)+1;
            if (third) col=line.find(',',col)+1;
            auto tuple=string_view(line).substr(i);
            if (keep.at(number(string_view(line).substr(col)))) out.write_row(tuple);
            ++out.total;
            // Check the numeric prefix after each row separator. The
            // pinned dump has no embedded row separators in these tables.
            if (line[i]<'0' || line[i]>'9') throw runtime_error("bad row key");
            auto j=line.find("),(",col);
            if (j==string::npos) {
                if (line.compare(line.size()-2,2,");")!=0) throw runtime_error("short insert");
                break;
            }
            i=j+3;
        }
    }
    for (auto& [name,out]:data) {
        clog << name << " kept " << out.kept << " of " << out.total << endl;
        if (!out.kept) throw runtime_error("missing table");
    }
    if (!reference.count("sample")) throw runtime_error("no sample");
}
