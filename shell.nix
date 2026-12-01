{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  packages = with pkgs; [
    stdenv.cc.cc.lib
    zlib
  ];
  shellHook = ''
    # Expose system NVIDIA drivers and C++ libraries to pip packages
    export LD_LIBRARY_PATH="/run/opengl-driver/lib:/run/opengl-driver-32/lib:${pkgs.stdenv.cc.cc.lib}/lib:${pkgs.zlib}/lib:$LD_LIBRARY_PATH"
    echo "CUDA driver and C++ libraries injected for PyTorch!"
  '';
}
