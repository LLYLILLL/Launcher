// SPDX-License-Identifier: GPL-3.0-or-later
// Read-only import for the single-player campaign map. Never write legacy or native slots.
#pragma once
#include <array>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <optional>
#include <set>
#include <string_view>
#include <filesystem>
#include <SDL3/SDL.h>
#include "platform/saves.hpp"

namespace d2k::platform::legacy_campaign {
namespace fs = std::filesystem;
struct Entry {
    fs::path path;
    std::string label;
    bool battle;
    int mission, house, level;
    std::string title() const {
        const char* houses[]={"아트레이데스","하코넨","오르도스"};
        return label+"  "+houses[house]+"  "+std::to_string(mission)+"번째 임무";
    }
    std::string difficulty() const {
        const char* levels[]={"쉬움","보통","어려움"};
        return levels[level];
    }
};
inline bool matchingMission(std::istream& src,int house,int mission,std::uintmax_t size) {
    // Match a unique original map and mission pair in one pass. Retain split tokens across buffers.
    src.seekg(0);
    std::array<char,65536+8> buf{};
    size_t prev=0;
    std::set<std::string> maps,scripts;
    while(size) {
        auto n=static_cast<size_t>(std::min<std::uintmax_t>(65536,size));
        if(!src.read(buf.data()+prev,n))return false;
        size-=n;
        for(size_t i=0;i<n;++i){
            char& c=buf[prev+i];if(c>='a' && c<='z')c-='a'-'A';
        }
        const size_t len=n+prev;
        for(size_t i=0;i+8<len;++i) {
            const char* p=buf.data()+i;
            if(p[8] || p[4]!='.' || p[2]!='V' || p[1]<'1' || p[1]>'9' || (p[3]!='1' && p[3]!='2') ||
               (p[0]!='H' && p[0]!='A' && p[0]!='O'))continue;
            const std::string_view ext(p+5,3);
            if(ext=="MAP") maps.emplace(p,4);
            if(ext=="MIS") scripts.emplace(p,4);
        }
        prev=std::min<size_t>(len,8);
        std::memmove(buf.data(),buf.data()+len-prev,prev);
    }
    int pairs=0;
    for(const auto& name:maps) if(scripts.count(name)){
        if(name[0]!="AHO"[house] || name[1]!='0'+mission) return false;
        ++pairs;
    }
    return pairs==1;
}
inline std::optional<Entry> read(const fs::path& path, bool verify=false) {
    const auto name=path.filename().u8string();
    if(name.size()<6 || name.size()>13) return {};
    std::string id(name.begin(),name.end());
    for(char& c:id)if(c>='a' && c<='z') c-='a'-'A';
    if(id[0]!='S' || id.substr(id.size()-4)!=".SAV" || id.find_first_not_of("0123456789",1)!=id.size()-4)return {};
    std::error_code ec;
    if(!fs::is_regular_file(fs::symlink_status(path,ec)) || ec)return {};
    const auto size=fs::file_size(path,ec);
    if(ec || size<248 || size>128*1024*1024) return {};
    std::ifstream f(path,std::ios::binary);
    std::array<unsigned char,248>b{};
    if(!f.read(reinterpret_cast<char*>(b.data()),b.size()))return {};
    auto u16=[&](size_t i){return int(b[i])+(int(b[i+1])<<8);};
    if(u16(0)!=216 || u16(2)!=0 || b[4]>1 || u16(8)!=655 || u16(10)!=0 ||
       u16(218)!=0 || u16(220)!=0 || b[216]<1 || b[216]>9 || b[217]>2 || u16(222)>2)return {};
    const bool battle=b[4]==1;
    if((size>248)!=battle || (verify && battle && !matchingMission(f,b[217],b[216],size)))return {};
    return Entry{path,id.substr(0,id.size()-4),battle,b[216],b[217],u16(222)};
}
struct Browser {
    bool active=false;
    int index=0;
    float scroll=0;
    std::vector<Entry> files;
    std::string error;
    void open() {
        *this={};
        active=true;
        const auto* root=SDL_getenv("D2K_KO_MISSIONS");
        if(!root || !*root) return;
        const fs::path dir=fs::path(std::u8string_view(reinterpret_cast<const char8_t*>(root))).parent_path().parent_path()/"GameSave";
        std::error_code ec;
        for(fs::directory_iterator it(dir,ec),end; !ec && it!=end; it.increment(ec))
            if(auto file=read(it->path()))files.push_back(*file);
        std::sort(files.begin(),files.end(),[](const Entry& a,const Entry& b){
            if(a.battle!=b.battle)return a.battle<b.battle;
            if(a.label.size()!=b.label.size())return a.label.size()<b.label.size();
            return a.label<b.label;});
    }
};
inline thread_local Browser browser;
}
