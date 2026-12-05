package schema

import (
	"encoding/json"
	"errors"
	"runtime"
	"strings"
	"testing"
)

func TestValidate(t *testing.T) {
	cases := []struct {
		name   string
		schema string
		value  string
		want   string // the reason, empty when the value is accepted
	}{
		{"type string accepts a string", `{"type":"string"}`, `"a"`, ""},
		{"type string rejects a number", `{"type":"string"}`, `5`, "$: type: expected string, got integer"},
		{"type number accepts a fraction", `{"type":"number"}`, `1.5`, ""},
		{"type number accepts an integer", `{"type":"number"}`, `3`, ""},
		{"type number rejects a string", `{"type":"number"}`, `"3"`, "$: type: expected number, got string"},
		{"type integer accepts an integer", `{"type":"integer"}`, `-7`, ""},
		{"type integer accepts 2.0", `{"type":"integer"}`, `2.0`, ""},
		{"type integer accepts 1e3", `{"type":"integer"}`, `1e3`, ""},
		{"type integer rejects a fraction", `{"type":"integer"}`, `1.5`, "$: type: expected integer, got number"},
		{"type integer rejects 1e-3", `{"type":"integer"}`, `1e-3`, "$: type: expected integer, got number"},
		{"type boolean accepts false", `{"type":"boolean"}`, `false`, ""},
		{"type boolean rejects null", `{"type":"boolean"}`, `null`, "$: type: expected boolean, got null"},
		{"type null accepts null", `{"type":"null"}`, `null`, ""},
		{"type null rejects false", `{"type":"null"}`, `false`, "$: type: expected null, got boolean"},
		{"type array accepts an array", `{"type":"array"}`, `[]`, ""},
		{"type array rejects an object", `{"type":"array"}`, `{}`, "$: type: expected array, got object"},
		{"type object accepts an object", `{"type":"object"}`, `{}`, ""},
		{"type object rejects an array", `{"type":"object"}`, `[1]`, "$: type: expected object, got array"},
		{"type list accepts the first", `{"type":["string","null"]}`, `"a"`, ""},
		{"type list accepts the second", `{"type":["string","null"]}`, `null`, ""},
		{"type list rejects another", `{"type":["string","null"]}`, `true`, "$: type: expected string or null, got boolean"},
		{"no type accepts anything", `{}`, `[1,"a",null]`, ""},

		{"properties checks a known property", `{"properties":{"age":{"type":"integer"}}}`, `{"age":"old"}`, "$.age: type: expected integer, got string"},
		{"properties accepts a match", `{"properties":{"age":{"type":"integer"}}}`, `{"age":41}`, ""},
		{"properties allows a missing one", `{"properties":{"age":{"type":"integer"}}}`, `{}`, ""},
		{"properties ignores a non-object", `{"properties":{"age":{"type":"integer"}}}`, `"x"`, ""},
		{"properties nests", `{"properties":{"a":{"properties":{"b":{"type":"string"}}}}}`, `{"a":{"b":1}}`, "$.a.b: type: expected string, got integer"},
		{"properties quotes an odd name", `{"properties":{"first name":{"type":"string"}}}`, `{"first name":1}`, `$["first name"]: type: expected string, got integer`},
		{"properties reports the first name in order", `{"properties":{"b":{"type":"string"},"a":{"type":"string"}}}`, `{"b":1,"a":2}`, "$.a: type: expected string, got integer"},

		{"required accepts a present property", `{"required":["title"]}`, `{"title":null}`, ""},
		{"required rejects a missing property", `{"required":["title","city"]}`, `{"title":"x"}`, `$: required: property "city" is missing`},
		{"required is checked inside items", `{"items":{"required":["id"]}}`, `[{"id":1},{}]`, `$[1]: required: property "id" is missing`},

		{"additionalProperties false rejects an extra", `{"properties":{"a":{}},"additionalProperties":false}`, `{"a":1,"b":2}`, `$: additionalProperties: property "b" is not allowed`},
		{"additionalProperties false accepts the listed", `{"properties":{"a":{}},"additionalProperties":false}`, `{"a":1}`, ""},
		{"additionalProperties true accepts an extra", `{"properties":{"a":{}},"additionalProperties":true}`, `{"a":1,"b":2}`, ""},
		{"additionalProperties schema checks an extra", `{"properties":{"a":{}},"additionalProperties":{"type":"string"}}`, `{"a":1,"b":2}`, "$.b: type: expected string, got integer"},
		{"additionalProperties schema accepts a match", `{"additionalProperties":{"type":"string"}}`, `{"b":"x"}`, ""},

		{"items accepts matching items", `{"items":{"type":"string"}}`, `["a","b"]`, ""},
		{"items rejects with the index", `{"items":{"type":"string"}}`, `["a","b",3]`, "$[2]: type: expected string, got integer"},
		{"items under a property", `{"properties":{"tags":{"items":{"type":"string"}}}}`, `{"tags":[1]}`, "$.tags[0]: type: expected string, got integer"},

		{"enum accepts a listed string", `{"enum":["full-time","part-time"]}`, `"part-time"`, ""},
		{"enum rejects another string", `{"enum":["full-time","part-time"]}`, `"contract"`, "$: enum: value is not in the list"},
		{"enum compares numbers by value", `{"enum":[1,2]}`, `2.0`, ""},
		{"enum does not mix types", `{"enum":[1,2]}`, `"1"`, "$: enum: value is not in the list"},
		{"enum compares arrays and objects", `{"enum":[[1,{"a":null}]]}`, `[1,{"a":null}]`, ""},
		{"enum accepts null", `{"enum":["a",null]}`, `null`, ""},

		{"const accepts the value", `{"const":"GBP"}`, `"GBP"`, ""},
		{"const rejects another", `{"const":"GBP"}`, `"EUR"`, "$: const: value differs"},
		{"const null", `{"const":null}`, `0`, "$: const: value differs"},
		{"const object ignores key order", `{"const":{"a":1,"b":2}}`, `{"b":2,"a":1}`, ""},

		{"minLength accepts the bound", `{"minLength":3}`, `"abc"`, ""},
		{"minLength rejects shorter", `{"minLength":3}`, `"ab"`, "$: minLength 3: length is 2"},
		{"minLength counts characters, not bytes", `{"minLength":3}`, `"éé"`, "$: minLength 3: length is 2"},
		{"minLength ignores a number", `{"minLength":3}`, `1`, ""},
		{"maxLength accepts the bound", `{"maxLength":3}`, `"ééé"`, ""},
		{"maxLength rejects longer", `{"maxLength":3}`, `"abcd"`, "$: maxLength 3: length is 4"},

		{"minimum accepts the bound", `{"minimum":0}`, `0`, ""},
		{"minimum rejects below", `{"minimum":0}`, `-5`, "$: minimum 0: got -5"},
		{"minimum compares decimals exactly", `{"minimum":0.1}`, `0.09999999999999999999`, "$: minimum 0.1: got 0.09999999999999999999"},
		{"minimum ignores a string", `{"minimum":0}`, `"-5"`, ""},
		{"maximum accepts the bound", `{"maximum":10}`, `10.0`, ""},
		{"maximum rejects above", `{"maximum":10}`, `1e2`, "$: maximum 10: got 1e2"},

		{"minItems accepts the bound", `{"minItems":1}`, `[1]`, ""},
		{"minItems rejects fewer", `{"minItems":1}`, `[]`, "$: minItems 1: has 0"},
		{"maxItems accepts the bound", `{"maxItems":2}`, `[1,2]`, ""},
		{"maxItems rejects more", `{"maxItems":2}`, `[1,2,3]`, "$: maxItems 2: has 3"},
		{"minItems 1.0 is the integer 1", `{"minItems":1.0}`, `[]`, "$: minItems 1: has 0"},
		{"minItems 1.0 accepts the bound", `{"minItems":1.0}`, `[1]`, ""},
		{"maxItems 2e0 is the integer 2", `{"maxItems":2e0}`, `[1,2,3]`, "$: maxItems 2: has 3"},
		{"minLength 3.00 is the integer 3", `{"minLength":3.00}`, `"ab"`, "$: minLength 3: length is 2"},
		{"maxLength 1e1 is the integer 10", `{"maxLength":1e1}`, `"abcdefghijk"`, "$: maxLength 10: length is 11"},

		{"annotations are ignored", `{"$schema":"x","$id":"y","$comment":"c","title":"t","description":"d","default":1,"examples":[2],"type":"string"}`, `"a"`, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s, err := Compile([]byte(tc.schema))
			if err != nil {
				t.Fatalf("Compile(%s): %v", tc.schema, err)
			}
			value, err := Decode([]byte(tc.value))
			if err != nil {
				t.Fatalf("Decode(%s): %v", tc.value, err)
			}
			got := ""
			if err := s.Validate(value); err != nil {
				got = err.Error()
			}
			if got != tc.want {
				t.Errorf("schema %s, value %s:\n got %q\nwant %q", tc.schema, tc.value, got, tc.want)
			}
		})
	}
}

func TestCompileRefuses(t *testing.T) {
	cases := []struct {
		name   string
		schema string
		want   string
	}{
		{"not JSON", `{"type":`, "schema is not valid JSON"},
		{"two values", `{} {}`, "schema is not valid JSON"},
		{"not an object", `["string"]`, "schema must be a JSON object"},
		{"unsupported keyword", `{"type":"string","pattern":"^a"}`, `schema: keyword "pattern" is not supported`},
		{"format is not checked, so refused", `{"type":"string","format":"date"}`, `schema: keyword "format" is not supported`},
		{"unsupported keyword in a property", `{"properties":{"title":{"oneOf":[]}}}`, `schema /properties/title: keyword "oneOf" is not supported`},
		{"unsupported keyword in items", `{"properties":{"tags":{"items":{"uniqueItems":true}}}}`, `schema /properties/tags/items: keyword "uniqueItems" is not supported`},
		{"unsupported keyword in additionalProperties", `{"additionalProperties":{"$ref":"#"}}`, `schema /additionalProperties: keyword "$ref" is not supported`},
		{"property name is escaped in the pointer", `{"properties":{"a/b":{"not":{}}}}`, `schema /properties/a~1b: keyword "not" is not supported`},
		{"unknown type name", `{"type":"text"}`, "schema: type must be a type name or a list of type names"},
		{"empty type list", `{"type":[]}`, "schema: type must be a type name or a list of type names"},
		{"type list with a non-string", `{"type":["string",1]}`, "schema: type must be a type name or a list of type names"},
		{"properties not an object", `{"properties":[]}`, "schema: properties must be an object"},
		{"property not a schema", `{"properties":{"a":true}}`, "schema /properties/a: must be a schema object"},
		{"required not a list of names", `{"required":["a",2]}`, "schema: required must be a list of property names"},
		{"additionalProperties not a schema", `{"additionalProperties":"no"}`, "schema /additionalProperties: must be a schema object"},
		{"items not a schema", `{"items":[{"type":"string"}]}`, "schema /items: must be a schema object"},
		{"enum empty", `{"enum":[]}`, "schema: enum must be a non-empty list"},
		{"enum not a list", `{"enum":"a"}`, "schema: enum must be a non-empty list"},
		{"minLength negative", `{"minLength":-1}`, "schema: minLength must be a non-negative integer"},
		{"maxLength fraction", `{"maxLength":1.5}`, "schema: maxLength must be a non-negative integer"},
		{"minItems string", `{"minItems":"1"}`, "schema: minItems must be a non-negative integer"},
		{"maxItems null", `{"maxItems":null}`, "schema: maxItems must be a non-negative integer"},
		{"minItems negative zero point five", `{"minItems":-0.5}`, "schema: minItems must be a non-negative integer"},
		{"minItems beyond any length", `{"minItems":1e30}`, "schema: minItems must be a non-negative integer"},
		{"minimum string", `{"minimum":"0"}`, "schema: minimum must be a number"},
		{"maximum out of range", `{"maximum":1e9999999}`, "schema: $.maximum: number 1e9999999 is out of range"},
		{"minItems out of range", `{"minItems":1e9999999}`, "schema: $.minItems: number 1e9999999 is out of range"},
		{"enum value out of range", `{"enum":[1,1e-9999999]}`, "schema: $.enum[1]: number 1e-9999999 is out of range"},
		{"const out of range in a property", `{"properties":{"n":{"const":1e9999999}}}`, "schema: $.properties.n.const: number 1e9999999 is out of range"},
		{"a keyword twice", `{"type":"string","type":"integer"}`, "schema: $.type: duplicate member"},
		{"a property twice", `{"properties":{"a":{"type":"string"},"a":{}}}`, "schema: $.properties.a: duplicate member"},
		{"a keyword twice in a property", `{"properties":{"a":{"minLength":3,"minLength":0}}}`, "schema: $.properties.a.minLength: duplicate member"},
		{"a member twice in a const", `{"const":{"k":1,"k":2}}`, "schema: $.const.k: duplicate member"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Compile([]byte(tc.schema))
			if err == nil {
				t.Fatalf("Compile(%s) accepted the schema", tc.schema)
			}
			if err.Error() != tc.want {
				t.Errorf("Compile(%s):\n got %q\nwant %q", tc.schema, err, tc.want)
			}
		})
	}
}

func TestDecodeRefusesMoreThanOneValue(t *testing.T) {
	for _, text := range []string{``, `{"a":1} {"a":2}`, `{"a":1}]`, `{"a":1} x`, `nul`} {
		if _, err := Decode([]byte(text)); err == nil {
			t.Errorf("Decode(%q) accepted the text", text)
		}
	}
	for _, text := range []string{`{"a":1}`, " [1] \n", `"x"`, `null`} {
		if _, err := Decode([]byte(text)); err != nil {
			t.Errorf("Decode(%q): %v", text, err)
		}
	}
}

func TestDecodeRefusesDuplicateMembersAndNumbersOutOfRange(t *testing.T) {
	cases := []struct {
		text string
		want string
	}{
		{`{"a":1,"a":2}`, "$.a: duplicate member"},
		{`{"a":1,"b":2,"a":1}`, "$.a: duplicate member"},
		{`{"a":{"b":[{"c":1},{"c":1,"d":2,"c":3}]}}`, "$.a.b[1].c: duplicate member"},
		// The same name written with an escape.
		{`{"a":1,"\u0061":2}`, "$.a: duplicate member"},
		{`{"first name":1,"first name":2}`, `$["first name"]: duplicate member`},
		{`{"":1,"":2}`, `$[""]: duplicate member`},
		{`1e9999999`, "$: number 1e9999999 is out of range"},
		{`{"a":[1,2e-9999999]}`, "$.a[1]: number 2e-9999999 is out of range"},
	}
	for _, tc := range cases {
		_, err := Decode([]byte(tc.text))
		if err == nil || err.Error() != tc.want {
			t.Errorf("Decode(%s): err = %v, want %q", tc.text, err, tc.want)
			continue
		}
		_, duplicate := errors.AsType[*DuplicateError](err)
		_, outOfRange := errors.AsType[*RangeError](err)
		if !duplicate && !outOfRange {
			t.Errorf("Decode(%s): the error is a %T", tc.text, err)
		}
	}
	// One name in two objects is no duplicate, and the largest and smallest exponents are numbers.
	for _, text := range []string{`{"a":{"x":1},"b":{"x":1}}`, `[{"a":1},{"a":1}]`, `{"a":{"a":{"a":1}}}`, `[1e400,1e-400]`} {
		if _, err := Decode([]byte(text)); err != nil {
			t.Errorf("Decode(%s): %v", text, err)
		}
	}
}

// The range is on the value: at most 400 significant digits, and an exponent from -400 to 400 in scientific notation.
func TestNumberRangeIsOnTheValueNotTheSpelling(t *testing.T) {
	zeros, nines := func(n int) string { return strings.Repeat("0", n) }, func(n int) string { return strings.Repeat("9", n) }
	cases := []struct {
		name string
		text string
		ok   bool
	}{
		// Each pair is one value in two spellings.
		{"1e400", `1e400`, true},
		{"1e400 as 10e399", `10e399`, true},
		{"1e400 as 0.1e401", `0.1e401`, true},
		{"1e400 with a capital and a sign", `1E+400`, true},
		{"1e400 written out", "1" + zeros(400), true},
		{"1e400 as a long integer and a negative exponent", "1" + zeros(500) + "e-100", true},
		{"-1e400", `-1e400`, true},
		{"1e401", `1e401`, false},
		{"1e401 as 10e400", `10e400`, false},
		{"1e401 as 0.1e402", `0.1e402`, false},
		{"1e401 written out", "1" + zeros(401), false},
		{"-1e401", `-1e401`, false},
		{"1e-400", `1e-400`, true},
		{"1e-400 as 0.1e-399", `0.1e-399`, true},
		{"1e-400 as 10e-401", `10e-401`, true},
		{"1e-400 written out", "0." + zeros(399) + "1", true},
		{"1e-400 as a long fraction and a positive exponent", "0." + zeros(500) + "1e101", true},
		{"1e-401", `1e-401`, false},
		{"1e-401 as 0.1e-400", `0.1e-400`, false},
		{"1e-401 as 10e-402", `10e-402`, false},
		{"1e-401 written out", "0." + zeros(400) + "1", false},
		// The pair the old exponent check told apart.
		{"1e1000001", `1e1000001`, false},
		{"1e1000001 as 10e1000000", `10e1000000`, false},
		{"an exponent beyond 64 bits", `1e99999999999999999999999999`, false},
		{"a negative exponent beyond 64 bits", `1e-99999999999999999999999999`, false},
		{"zero with a large exponent", `0e999999`, true},
		{"zero with an exponent beyond 64 bits", `0.000e99999999999999999999999999`, true},
		{"negative zero with a large negative exponent", `-0.0e-999999`, true},
		{"400 digits", nines(400), true},
		{"400 digits and the largest exponent", "9." + nines(399) + "e400", true},
		{"400 digits before zeros that do not count", nines(400) + zeros(50) + "e-50", true},
		{"400 digits after a decimal point and zeros", "0.000" + nines(400) + zeros(50), true},
		{"401 digits", nines(401), false},
		{"401 digits around a decimal point", "1." + zeros(399) + "1", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Decode([]byte(tc.text))
			_, outOfRange := errors.AsType[*RangeError](err)
			if tc.ok && err != nil {
				t.Fatalf("Decode: %v", err)
			}
			if !tc.ok && (!outOfRange || err.Error() != "$: number "+tc.text+" is out of range") {
				t.Fatalf("Decode: err = %v, want the number out of range", err)
			}
			// The same verdict where a schema states the number.
			_, err = Compile([]byte(`{"maximum":` + tc.text + `}`))
			if tc.ok && err != nil {
				t.Errorf("Compile: %v", err)
			}
			if !tc.ok && (err == nil || err.Error() != "schema: $.maximum: number "+tc.text+" is out of range") {
				t.Errorf("Compile: err = %v, want the number out of range", err)
			}
		})
	}
}

func TestEqualValuesInDifferentSpellingsValidateAlike(t *testing.T) {
	long := "1" + strings.Repeat("0", 300) + "e-300"
	cases := []struct {
		schema string
		value  string
		want   string
	}{
		{`{"const":1e400}`, `10e399`, ""},
		{`{"const":1e-400}`, `0.1e-399`, ""},
		{`{"enum":[1e400]}`, "1" + strings.Repeat("0", 400), ""},
		{`{"const":1e400}`, `1e399`, "$: const: value differs"},
		{`{"const":1}`, long, ""},
		{`{"type":"integer"}`, long, ""},
		{`{"type":"integer"}`, `1e400`, ""},
		{`{"type":"integer"}`, `1e-400`, "$: type: expected integer, got number"},
		{`{"minimum":1,"maximum":1}`, long, ""},
		{`{"maximum":1e400}`, `10e399`, ""},
		{`{"maximum":1e399}`, `10e399`, "$: maximum 1e399: got 10e399"},
		{`{"minimum":1e-399}`, `1e-400`, "$: minimum 1e-399: got 1e-400"},
		{`{"minimum":-1e400}`, `-10e399`, ""},
		// Zero is zero under any exponent.
		{`{"const":0}`, `0e999999`, ""},
		{`{"type":"integer"}`, `0e999999`, ""},
		{`{"type":"integer"}`, `0.0e-99999999999999999999999999`, ""},
		{`{"minimum":0,"maximum":0}`, `-0.0e-999999`, ""},
		{`{"minItems":0e999999}`, `[]`, ""},
	}
	for _, tc := range cases {
		s, err := Compile([]byte(tc.schema))
		if err != nil {
			t.Errorf("Compile(%s): %v", tc.schema, err)
			continue
		}
		value, err := Decode([]byte(tc.value))
		if err != nil {
			t.Errorf("Decode(%.40s): %v", tc.value, err)
			continue
		}
		got := ""
		if err := s.Validate(value); err != nil {
			got = err.Error()
		}
		if got != tc.want {
			t.Errorf("schema %s, value %.40s: got %q, want %q", tc.schema, tc.value, got, tc.want)
		}
	}
}

func TestNestingDeeperThan512LevelsIsRefused(t *testing.T) {
	arrays := func(n int) string { return strings.Repeat("[", n) + strings.Repeat("]", n) }
	objects := func(n int) string { return strings.Repeat(`{"a":`, n) + "1" + strings.Repeat("}", n) }
	const want = "arrays and objects are nested deeper than 512 levels"
	accepted := map[string]string{
		"512 arrays":                        arrays(512),
		"512 objects":                       objects(512),
		"256 objects around 256 arrays":     strings.Repeat(`{"a":`, 256) + arrays(256) + strings.Repeat("}", 256),
		"513 arrays side by side":           "[" + strings.Repeat("[],", 512) + "[]]",
		"brackets in a string":              `"` + strings.Repeat("[{", 600) + `"`,
		"brackets after an escaped quote":   `["\"` + strings.Repeat("[", 600) + `"]`,
		"brackets after an escaped slash":   `["\\","` + strings.Repeat("{", 600) + `"]`,
		"brackets in a member name":         `{"` + strings.Repeat("[", 600) + `":1}`,
		"511 arrays under a member":         `{"a":` + arrays(511) + `}`,
		"511 arrays beside 511 more arrays": `[` + arrays(511) + `,` + arrays(511) + `]`,
	}
	for name, text := range accepted {
		if _, err := Decode([]byte(text)); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	refused := map[string]string{
		"513 arrays":                    arrays(513),
		"513 objects":                   objects(513),
		"512 arrays under a member":     `{"a":` + arrays(512) + `}`,
		"257 objects around 256 arrays": strings.Repeat(`{"a":`, 257) + arrays(256) + strings.Repeat("}", 257),
		"20000 arrays":                  arrays(20000),
		// Judged before anything else, so the reason does not depend on what follows.
		"513 arrays that are never closed": strings.Repeat("[", 513),
	}
	for name, text := range refused {
		_, err := Decode([]byte(text))
		if _, deep := errors.AsType[*DepthError](err); !deep || err.Error() != want {
			t.Errorf("%s: err = %v, want %q", name, err, want)
		}
	}
	// A schema is a value like any other: 511 arrays in its const are 512 levels with the schema itself.
	if _, err := Compile([]byte(`{"const":` + arrays(511) + `}`)); err != nil {
		t.Errorf("a schema of 512 levels: %v", err)
	}
	if _, err := Compile([]byte(`{"const":` + arrays(512) + `}`)); err == nil || err.Error() != "schema: "+want {
		t.Errorf("a schema of 513 levels: err = %v, want %q", err, "schema: "+want)
	}
}

func TestErrorPathsAfterSiblingsAreLeft(t *testing.T) {
	cases := []struct {
		text string
		want string
	}{
		{`{"a":[1,2],"b":{"c":[0,{"d":1,"e":[],"d":2}]}}`, "$.b.c[1].d: duplicate member"},
		{`{"a":[[1],[2,1e401]]}`, "$.a[1][1]: number 1e401 is out of range"},
		{`{"first name":{"x":[{}]},"y":[{"z":1},{"z":1,"z":1}]}`, "$.y[1].z: duplicate member"},
		{`[{"a":{"b":1}},{"a":{"b":1,"first name":[0,0,1e-401]}}]`, `$[1].a["first name"][2]: number 1e-401 is out of range`},
	}
	for _, tc := range cases {
		if _, err := Decode([]byte(tc.text)); err == nil || err.Error() != tc.want {
			t.Errorf("Decode(%s): err = %v, want %q", tc.text, err, tc.want)
		}
	}
}

func TestValidatePathsAfterSiblingsAreLeft(t *testing.T) {
	cases := []struct {
		schema string
		value  string
		want   string
	}{
		{`{"additionalProperties":{"items":{"type":"integer"}}}`, `{"a":[1,2],"b":[3,"x"]}`, "$.b[1]: type: expected integer, got string"},
		{`{"properties":{"a":{"properties":{"b":{"items":{}}}},"c":{"type":"string"}}}`, `{"a":{"b":[0,0]},"c":2}`, "$.c: type: expected string, got integer"},
		{`{"items":{"additionalProperties":{"items":{"minimum":0}}}}`, `[{"first name":[0,1]},{"k":[0],"first name":[2,3,-1]}]`, `$[1]["first name"][2]: minimum 0: got -1`},
		{`{"items":{"items":{"type":"integer"}},"maxItems":1}`, `[[1,2],[3]]`, "$: maxItems 1: has 2"},
		{`{"properties":{"a":{"items":{"required":["id"]}}},"required":["b"]}`, `{"a":[{"id":1}]}`, `$: required: property "b" is missing`},
	}
	for _, tc := range cases {
		s, err := Compile([]byte(tc.schema))
		if err != nil {
			t.Errorf("Compile(%s): %v", tc.schema, err)
			continue
		}
		value, err := Decode([]byte(tc.value))
		if err != nil {
			t.Errorf("Decode(%s): %v", tc.value, err)
			continue
		}
		if err := s.Validate(value); err == nil || err.Error() != tc.want {
			t.Errorf("schema %s, value %s: err = %v, want %q", tc.schema, tc.value, err, tc.want)
		}
		// A second walk starts from the root again.
		if err := s.Validate(value); err == nil || err.Error() != tc.want {
			t.Errorf("schema %s, value %s, validated again: err = %v, want %q", tc.schema, tc.value, err, tc.want)
		}
	}
}

func TestValidateDoesNotCopyThePathForEveryValue(t *testing.T) {
	s, err := Compile([]byte(`{"type":"object","additionalProperties":{"type":"array","items":{"type":"integer"}}}`))
	if err != nil {
		t.Fatal(err)
	}
	// 256 KiB of member name above 100,000 elements: a path copied per element is 25 GiB of strings.
	name := strings.Repeat("n", 256<<10)
	items := make([]any, 100_000)
	for i := range items {
		items[i] = json.Number("7")
	}
	value := map[string]any{name: items}
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	err = s.Validate(value)
	runtime.ReadMemStats(&after)
	if err != nil {
		t.Fatalf("Validate: %.100s", err.Error())
	}
	if allocated := after.TotalAlloc - before.TotalAlloc; allocated > 16<<20 {
		t.Errorf("Validate allocated %d MiB, want under 16 MiB", allocated>>20)
	}

	// The path is still there when an error needs it: once, for the element that fails.
	items[99_999] = "x"
	runtime.ReadMemStats(&before)
	err = s.Validate(value)
	runtime.ReadMemStats(&after)
	if want := "$." + name + "[99999]: type: expected integer, got string"; err == nil || err.Error() != want {
		t.Errorf("Validate with a string as the last element: err = %.60v, want the path of that element", err)
	}
	if allocated := after.TotalAlloc - before.TotalAlloc; allocated > 16<<20 {
		t.Errorf("Validate with an error allocated %d MiB, want under 16 MiB", allocated>>20)
	}
}
