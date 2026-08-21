{
  description = "octree-dual-contouring nix flake";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-parts.url = "github:hercules-ci/flake-parts";
  };

  outputs = inputs:
    inputs.flake-parts.lib.mkFlake {inherit inputs;} {
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      perSystem = {pkgs, ...}: let
        dylibs = with pkgs; [
          wayland
          libxkbcommon
        ];
      in {
        devShells.default = pkgs.mkShell {
          buildInputs = with pkgs;
            [
              rustc
              cargo
              cargo-flamegraph
              perf-tools
              perf
              rustc
            ]
            ++ dylibs;

          LD_LIBRARY_PATH = "${pkgs.lib.makeLibraryPath dylibs}";
        };
      };
    };
}
