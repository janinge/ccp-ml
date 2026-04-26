{
  description = "Nix + uv development environment for Marimo-based EO/ML work";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { nixpkgs, flake-utils, ... }:
    flake-utils.lib.eachSystem [
      "x86_64-linux"
      "aarch64-linux"
      "x86_64-darwin"
      "aarch64-darwin"
    ] (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
        };
        lib = pkgs.lib;
        python = pkgs.python312;
        nativeLibs = with pkgs; [
          expat
          gdal
          proj
          geos
          libspatialite
          libtiff
          sqlite
          stdenv.cc.cc.lib
          zlib
        ];
        commonPackages = with pkgs; [
          duckdb
          git
          pkg-config
          python
          uv
        ];

        mkDevShell =
          extraBuildInputs:
          pkgs.mkShell {
            packages =
              commonPackages
              ++ lib.optionals pkgs.stdenv.isLinux [
                pkgs.patchelf
              ]
              ++ lib.optionals pkgs.stdenv.isDarwin [
                pkgs.libiconv
              ];
            buildInputs = nativeLibs ++ extraBuildInputs;

            UV_PROJECT_ENVIRONMENT = ".venv";
            UV_PYTHON_DOWNLOADS = "never";
            PYTHONNOUSERSITE = "1";
            GDAL_CONFIG = "${pkgs.gdal}/bin/gdal-config";
            GEOS_CONFIG = "${pkgs.geos}/bin/geos-config";
            GDAL_DATA = "${pkgs.gdal}/share/gdal";
            PROJ_DATA = "${pkgs.proj}/share/proj";
            PROJ_LIB = "${pkgs.proj}/share/proj";

            shellHook =
              let
                libPath = lib.makeLibraryPath (nativeLibs ++ extraBuildInputs);
              in
              ''
                export LD_LIBRARY_PATH="${libPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                ${lib.optionalString pkgs.stdenv.isDarwin ''
                  export DYLD_LIBRARY_PATH="${libPath}''${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
                ''}
                if [ -f .venv/bin/activate ]; then
                  . .venv/bin/activate
                fi
                # Keep the project venv active, but force Nix's uv ahead of .venv/bin.
                export PATH="${pkgs.uv}/bin:''${PATH}"
                echo "Python: $(python --version)"
                echo "Use 'uv sync' for the base environment."
                echo "Use 'uv sync --group eo --group widgets --group models' for the full EO/ML stack."
              '';
          };
      in
      {
        devShells =
          {
            default = mkDevShell [ ];
          }
          // lib.optionalAttrs pkgs.stdenv.isLinux {
            gpu =
              (mkDevShell (
                with pkgs.cudaPackages;
                [
                  cudatoolkit
                ]
              )).overrideAttrs
                (old: {
                  shellHook =
                    old.shellHook
                    + ''
                      export LD_LIBRARY_PATH="/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                    '';
                });
          };

        formatter = pkgs.nixfmt;
      }
    );
}
