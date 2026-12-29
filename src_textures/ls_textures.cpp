// Shows the game a copy of one picture pack that also holds the Los Santos pictures. The game's own file stays as it is.
// This port (VIbe_runtime.dll) opens .ttpf packs with CreateFileW; that one call is led to the copy. No copy, or a copy made
// from another version of the pack: the game's own pack is opened as always.
#include <windows.h>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cwchar>
static FILE* L;
static const int N = 4;
static const wchar_t* const names[N] = {L"ttdb_props_0_3.ttpf", L"ttdb_props_1_3.ttpf", L"ttdb_props_2_3.ttpf", L"ttdb_props_3_3.ttpf"};
static wchar_t copy_path[N][700];
static unsigned long long stock_size[N];              // sizes of the packs the copies were made from; all or none
static decltype(&CreateFileW) oC;
static std::atomic<int> opened;
static bool ends(const wchar_t* p, const wchar_t* e) { size_t a = wcslen(p), b = wcslen(e); return a >= b && !_wcsicmp(p + a - b, e); }
static HANDLE WINAPI C(LPCWSTR p, DWORD a, DWORD s, LPSECURITY_ATTRIBUTES sa, DWORD d, DWORD f, HANDLE t) {
    for (int n = 0; p && n < N; n++) if (!(a & (GENERIC_WRITE | GENERIC_ALL)) && !wcsstr(p, L"\\ls_textures\\") && ends(p, names[n])) {
        WIN32_FILE_ATTRIBUTE_DATA i{};
        if (GetFileAttributesExW(p, GetFileExInfoStandard, &i) && ((unsigned long long)i.nFileSizeHigh << 32 | i.nFileSizeLow) == stock_size[n]) {
            HANDLE h = oC(copy_path[n], a, s | FILE_SHARE_READ, sa, d, f, t);
            if (h != INVALID_HANDLE_VALUE) { if (opened++ < 12 && L) { fprintf(L, "the game opened pack %d: it sees the copy\n", n); fflush(L); } return h; }
            if (L) { fprintf(L, "the copy did not open (%lu); the game gets its own pack\n", GetLastError()); fflush(L); }
        } else if (L) { fprintf(L, "the game's pack is another version than the copy; left alone\n"); fflush(L); }
    }
    return oC(p, a, s, sa, d, f, t);
}
static int hook(HMODULE m) {
    auto b = (BYTE*)m; auto nt = (IMAGE_NT_HEADERS*)(b + ((IMAGE_DOS_HEADER*)b)->e_lfanew); int k = 0;
    for (auto d = (IMAGE_IMPORT_DESCRIPTOR*)(b + nt->OptionalHeader.DataDirectory[1].VirtualAddress); d->Name; d++)
        for (auto t = (IMAGE_THUNK_DATA*)(b + d->OriginalFirstThunk), s = (IMAGE_THUNK_DATA*)(b + d->FirstThunk); t->u1.AddressOfData; t++, s++)
            if (!IMAGE_SNAP_BY_ORDINAL(t->u1.Ordinal) && !strcmp((char*)((IMAGE_IMPORT_BY_NAME*)(b + t->u1.AddressOfData))->Name, "CreateFileW")) {
                DWORD p; oC = (decltype(oC))s->u1.Function;
                if (!VirtualProtect(s, 8, PAGE_READWRITE, &p)) continue;
                InterlockedExchangePointer((void**)s, (void*)&C); VirtualProtect(s, 8, p, &p); k++;
            }
    return k;
}
static DWORD WINAPI T(void*) {
    HMODULE m = nullptr;
    for (int i = 0; i < 20000 && !(m = GetModuleHandleW(L"VIbe_runtime.dll")); i++) Sleep(1);
    int k = m ? hook(m) : 0;
    if (L) { fprintf(L, m ? "ready: %d call(s) led to the copy, of %d packs\n" : "VIbe_runtime.dll not found\n", k, N); fflush(L); }
    return 0;
}
BOOL WINAPI DllMain(HINSTANCE h, DWORD w, void*) {
    if (w != DLL_PROCESS_ATTACH) return TRUE;
    wchar_t p[600]; GetModuleFileNameW(h, p, 600); *wcsrchr(p, L'\\') = 0;
    wchar_t q[700]; swprintf(q, 700, L"%s\\ls_textures\\ls_textures.log", p); L = _wfopen(q, L"w");
    for (int n = 0; n < N; n++) swprintf(copy_path[n], 700, L"%s\\ls_textures\\%s", p, names[n]);
    swprintf(q, 700, L"%s\\ls_textures\\made_from.txt", p);
    if (FILE* f = _wfopen(q, L"r")) { for (int n = 0; n < N; n++) if (fscanf(f, "%llu", &stock_size[n]) != 1) stock_size[n] = 0; fclose(f); }
    bool all = true;
    for (int n = 0; n < N; n++) all = all && stock_size[n] && GetFileAttributesW(copy_path[n]) != INVALID_FILE_ATTRIBUTES;
    if (all) CloseHandle(CreateThread(0, 0, T, 0, 0, 0));
    return TRUE;
}
