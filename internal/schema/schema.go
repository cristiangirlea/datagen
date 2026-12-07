// Package schema checks JSON values against the subset of JSON Schema that recipes use.
package schema

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/big"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Schema is a compiled schema; a zero field means the keyword is absent.
type Schema struct {
	types        []string
	properties   map[string]*Schema
	required     []string
	additional   *Schema
	noAdditional bool
	items        *Schema
	enum         []any
	constant     any
	hasConst     bool
	minLength    *int
	maxLength    *int
	minItems     *int
	maxItems     *int
	minimum      *bound
	maximum      *bound
}

type bound struct {
	text  string
	value *big.Rat
}

// DuplicateError names an object member that appears twice; a decoder would keep only the last.
type DuplicateError struct {
	Path string
}

func (e *DuplicateError) Error() string {
	return e.Path + ": duplicate member"
}

// The one numeric range, on the value in scientific notation and not on its spelling.
const (
	maxDigits   = 400
	maxExponent = 400
)

// maxDepth is how many arrays and objects may be open at once.
const maxDepth = 512

// RangeError names a number outside the range the exact arithmetic works in.
type RangeError struct {
	Path   string
	Number string
}

func (e *RangeError) Error() string {
	return e.Path + ": number " + e.Number + " is out of range"
}

// DepthError reports arrays and objects nested deeper than maxDepth.
type DepthError struct{}

func (*DepthError) Error() string {
	return "arrays and objects are nested deeper than " + strconv.Itoa(maxDepth) + " levels"
}

// Decode reads exactly one JSON value and keeps the text of its numbers.
func Decode(data []byte) (any, error) {
	// First, and on the bytes alone: no decoder below follows a value deeper than this.
	if tooDeep(data) {
		return nil, &DepthError{}
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, errors.New("more than one JSON value")
	}
	// A member that appears twice is gone from the decoded value, so the text is read again.
	ranged := func(path []Step, first []byte) error {
		if c := first[0]; (c == '-' || (c >= '0' && c <= '9')) && !inRange(string(first)) {
			return &RangeError{Path: pathString(path), Number: string(first)}
		}
		return nil
	}
	if err := (&scanner{data: data, visit: ranged}).value(); err != nil {
		return nil, err
	}
	return v, nil
}

// Scan reads exactly one JSON value without building it, so its memory grows with the nesting, and with the member names of the objects that are open, not with the size.
// It is Decode without the depth limit and the number range, for JSON that is not a recipe, a schema or a record: of valid JSON it refuses only a member that appears twice.
// visit is shown each value's path and first token, the text of a scalar or an opening bracket, and ends the scan with its error; both slices are only valid during the call.
func Scan(data []byte, visit func(path []Step, first []byte) error) error {
	// json.Valid builds nothing either, and accepts no nesting deeper than 10000 levels: that bounds the scanner's recursion.
	if !json.Valid(data) {
		return errors.New("not one JSON value")
	}
	return (&scanner{data: data, visit: visit}).value()
}

// tooDeep counts open brackets outside strings.
func tooDeep(data []byte) bool {
	depth, inString := 0, false
	for i := 0; i < len(data); i++ {
		switch c := data[i]; {
		case inString:
			if c == '\\' {
				i++
			} else if c == '"' {
				inString = false
			}
		case c == '"':
			inString = true
		case c == '[' || c == '{':
			if depth++; depth > maxDepth {
				return true
			}
		case c == ']' || c == '}':
			depth--
		}
	}
	return false
}

// step is one component of a path: a member name, or an index when inArray is set.
type step struct {
	name    string
	index   int
	inArray bool
}

// trail is the path to a value as a stack, so a long member name is held once however many values lie below it.
type trail []step

// String formats the path; only an error needs it.
func (t trail) String() string {
	var b strings.Builder
	b.WriteByte('$')
	for _, st := range t {
		if st.inArray {
			b.WriteByte('[')
			b.WriteString(strconv.Itoa(st.index))
			b.WriteByte(']')
		} else {
			b.WriteString(childPath("", st.name))
		}
	}
	return b.String()
}

// Step is one component of the path Scan shows: a member name, or an index when InArray is set.
type Step struct {
	Name    []byte
	Index   int
	InArray bool
}

func pathString(path []Step) string {
	t := make(trail, len(path))
	for i, st := range path {
		t[i] = step{name: string(st.Name), index: st.Index, inArray: st.InArray}
	}
	return t.String()
}

// scanner walks text that is known to be one valid JSON value.
type scanner struct {
	data  []byte
	pos   int
	path  []Step
	visit func(path []Step, first []byte) error
}

// names is the member names of one object: while they are few they are compared one by one, so a small object costs no allocation.
type names struct {
	few  [8][]byte
	n    int
	many map[string]struct{}
}

// add reports whether the name was there already.
func (ns *names) add(name []byte) bool {
	if ns.many == nil {
		for _, seen := range ns.few[:ns.n] {
			if bytes.Equal(seen, name) {
				return true
			}
		}
		if ns.n < len(ns.few) {
			ns.few[ns.n] = name
			ns.n++
			return false
		}
		ns.many = make(map[string]struct{}, 2*len(ns.few))
		for _, seen := range ns.few {
			ns.many[string(seen)] = struct{}{}
		}
	}
	if _, seen := ns.many[string(name)]; seen {
		return true
	}
	ns.many[string(name)] = struct{}{}
	return false
}

func (s *scanner) space() {
	for s.pos < len(s.data) && (s.data[s.pos] == ' ' || s.data[s.pos] == '\t' || s.data[s.pos] == '\r' || s.data[s.pos] == '\n') {
		s.pos++
	}
}

// scalar returns the text of the string, number or literal at the position, and moves past it.
func (s *scanner) scalar() []byte {
	start := s.pos
	if s.data[s.pos] == '"' {
		for s.pos++; s.data[s.pos] != '"'; s.pos++ {
			if s.data[s.pos] == '\\' {
				s.pos++
			}
		}
		s.pos++
		return s.data[start:s.pos]
	}
	// A number or a literal ends where the next token or the text does.
	for ; s.pos < len(s.data); s.pos++ {
		switch s.data[s.pos] {
		case ',', ']', '}', ' ', '\t', '\r', '\n':
			return s.data[start:s.pos]
		}
	}
	return s.data[start:]
}

// memberName is the name a decoder reads from the text of a string.
func memberName(text []byte) []byte {
	// Without an escape, valid UTF-8 between the quotes is the name itself.
	if inner := text[1 : len(text)-1]; bytes.IndexByte(inner, '\\') < 0 && utf8.Valid(inner) {
		return inner
	}
	var name string
	json.Unmarshal(text, &name)
	return []byte(name)
}

// value reads one value.
func (s *scanner) value() error {
	s.space()
	open := s.data[s.pos]
	if open != '{' && open != '[' {
		return s.visit(s.path, s.scalar())
	}
	if err := s.visit(s.path, s.data[s.pos:s.pos+1]); err != nil {
		return err
	}
	s.pos++
	var seen names
	for i := 0; ; i++ {
		s.space()
		// The closing bracket, two after its opening one in ASCII.
		if s.data[s.pos] == open+2 {
			s.pos++
			return nil
		}
		if i > 0 {
			// The comma.
			s.pos++
			s.space()
		}
		st := Step{Index: i, InArray: true}
		if open == '{' {
			st = Step{Name: memberName(s.scalar())}
		}
		s.path = append(s.path, st)
		if open == '{' {
			if seen.add(st.Name) {
				return &DuplicateError{Path: pathString(s.path)}
			}
			// The colon.
			s.space()
			s.pos++
		}
		if err := s.value(); err != nil {
			return err
		}
		s.path = s.path[:len(s.path)-1]
	}
}

// Compile refuses any keyword it cannot check, so no rule is silently skipped.
func Compile(raw []byte) (*Schema, error) {
	v, err := Decode(raw)
	if err != nil {
		switch err.(type) {
		case *DuplicateError, *RangeError, *DepthError:
			return nil, fmt.Errorf("schema: %w", err)
		}
		return nil, errors.New("schema is not valid JSON")
	}
	obj, ok := v.(map[string]any)
	if !ok {
		return nil, errors.New("schema must be a JSON object")
	}
	return compile(obj, "")
}

func compile(obj map[string]any, ptr string) (*Schema, error) {
	s := &Schema{}
	bad := func(key, problem string) error {
		return fmt.Errorf("%s: %s %s", where(ptr), key, problem)
	}
	// Sorted, so the same broken schema always reports the same keyword.
	for _, key := range sortedKeys(obj) {
		val := obj[key]
		switch key {
		case "title", "description", "$schema", "$id", "$comment", "default", "examples":
		case "type":
			types, ok := typeList(val)
			if !ok {
				return nil, bad(key, "must be a type name or a list of type names")
			}
			s.types = types
		case "properties":
			props, ok := val.(map[string]any)
			if !ok {
				return nil, bad(key, "must be an object")
			}
			s.properties = make(map[string]*Schema, len(props))
			for _, name := range sortedKeys(props) {
				sub, err := compileSub(props[name], ptr+"/properties/"+escapePointer(name))
				if err != nil {
					return nil, err
				}
				s.properties[name] = sub
			}
		case "required":
			names, ok := stringList(val)
			if !ok {
				return nil, bad(key, "must be a list of property names")
			}
			s.required = names
		case "additionalProperties":
			if allowed, ok := val.(bool); ok {
				s.noAdditional = !allowed
				break
			}
			sub, err := compileSub(val, ptr+"/additionalProperties")
			if err != nil {
				return nil, err
			}
			s.additional = sub
		case "items":
			sub, err := compileSub(val, ptr+"/items")
			if err != nil {
				return nil, err
			}
			s.items = sub
		case "enum":
			list, ok := val.([]any)
			if !ok || len(list) == 0 {
				return nil, bad(key, "must be a non-empty list")
			}
			s.enum = list
		case "const":
			s.constant, s.hasConst = val, true
		case "minLength", "maxLength", "minItems", "maxItems":
			n, ok := count(val)
			if !ok {
				return nil, bad(key, "must be a non-negative integer")
			}
			switch key {
			case "minLength":
				s.minLength = &n
			case "maxLength":
				s.maxLength = &n
			case "minItems":
				s.minItems = &n
			case "maxItems":
				s.maxItems = &n
			}
		case "minimum", "maximum":
			num, ok := val.(json.Number)
			if !ok {
				return nil, bad(key, "must be a number")
			}
			rat, ok := toRat(num)
			if !ok {
				return nil, bad(key, "is out of range")
			}
			b := &bound{text: num.String(), value: rat}
			if key == "minimum" {
				s.minimum = b
			} else {
				s.maximum = b
			}
		default:
			return nil, fmt.Errorf("%s: keyword %q is not supported", where(ptr), key)
		}
	}
	return s, nil
}

func compileSub(val any, ptr string) (*Schema, error) {
	obj, ok := val.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("%s: must be a schema object", where(ptr))
	}
	return compile(obj, ptr)
}

// Validate returns nil, or an error naming the JSON path and the rule that failed.
func (s *Schema) Validate(v any) error {
	return s.validate(v, &trail{})
}

// validate formats the path only for an error: a string built per value would copy a long member name once for every value below it.
func (s *Schema) validate(v any, path *trail) error {
	if len(s.types) > 0 && !s.typeMatches(v) {
		return fmt.Errorf("%s: type: expected %s, got %s", path, strings.Join(s.types, " or "), typeName(v))
	}
	if len(s.enum) > 0 {
		found := false
		for _, allowed := range s.enum {
			if equal(v, allowed) {
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("%s: enum: value is not in the list", path)
		}
	}
	if s.hasConst && !equal(v, s.constant) {
		return fmt.Errorf("%s: const: value differs", path)
	}
	switch x := v.(type) {
	case string:
		length := utf8.RuneCountInString(x)
		if s.minLength != nil && length < *s.minLength {
			return fmt.Errorf("%s: minLength %d: length is %d", path, *s.minLength, length)
		}
		if s.maxLength != nil && length > *s.maxLength {
			return fmt.Errorf("%s: maxLength %d: length is %d", path, *s.maxLength, length)
		}
	case json.Number:
		if s.minimum == nil && s.maximum == nil {
			break
		}
		rat, ok := toRat(x)
		if !ok {
			return fmt.Errorf("%s: number %s is out of range", path, x)
		}
		if s.minimum != nil && rat.Cmp(s.minimum.value) < 0 {
			return fmt.Errorf("%s: minimum %s: got %s", path, s.minimum.text, x)
		}
		if s.maximum != nil && rat.Cmp(s.maximum.value) > 0 {
			return fmt.Errorf("%s: maximum %s: got %s", path, s.maximum.text, x)
		}
	case []any:
		if s.minItems != nil && len(x) < *s.minItems {
			return fmt.Errorf("%s: minItems %d: has %d", path, *s.minItems, len(x))
		}
		if s.maxItems != nil && len(x) > *s.maxItems {
			return fmt.Errorf("%s: maxItems %d: has %d", path, *s.maxItems, len(x))
		}
		if s.items != nil {
			for i, item := range x {
				*path = append(*path, step{index: i, inArray: true})
				if err := s.items.validate(item, path); err != nil {
					return err
				}
				*path = (*path)[:len(*path)-1]
			}
		}
	case map[string]any:
		for _, name := range s.required {
			if _, ok := x[name]; !ok {
				return fmt.Errorf("%s: required: property %q is missing", path, name)
			}
		}
		// Sorted, so a record that breaks two rules always reports the same one.
		for _, name := range sortedKeys(x) {
			sub, known := s.properties[name]
			if !known {
				if s.noAdditional {
					return fmt.Errorf("%s: additionalProperties: property %q is not allowed", path, name)
				}
				sub = s.additional
			}
			if sub != nil {
				*path = append(*path, step{name: name})
				if err := sub.validate(x[name], path); err != nil {
					return err
				}
				*path = (*path)[:len(*path)-1]
			}
		}
	}
	return nil
}

func (s *Schema) typeMatches(v any) bool {
	for _, t := range s.types {
		switch t {
		case "null":
			if v == nil {
				return true
			}
		case "boolean":
			if _, ok := v.(bool); ok {
				return true
			}
		case "string":
			if _, ok := v.(string); ok {
				return true
			}
		case "number":
			if _, ok := v.(json.Number); ok {
				return true
			}
		case "integer":
			if n, ok := v.(json.Number); ok && isInteger(n) {
				return true
			}
		case "array":
			if _, ok := v.([]any); ok {
				return true
			}
		case "object":
			if _, ok := v.(map[string]any); ok {
				return true
			}
		}
	}
	return false
}

func typeName(v any) string {
	switch x := v.(type) {
	case nil:
		return "null"
	case bool:
		return "boolean"
	case string:
		return "string"
	case json.Number:
		if isInteger(x) {
			return "integer"
		}
		return "number"
	case []any:
		return "array"
	case map[string]any:
		return "object"
	}
	return "unknown"
}

var typeNames = map[string]bool{
	"null": true, "boolean": true, "string": true, "number": true,
	"integer": true, "array": true, "object": true,
}

func typeList(val any) ([]string, bool) {
	if name, ok := val.(string); ok {
		return []string{name}, typeNames[name]
	}
	names, ok := stringList(val)
	if !ok || len(names) == 0 {
		return nil, false
	}
	for _, name := range names {
		if !typeNames[name] {
			return nil, false
		}
	}
	return names, true
}

func stringList(val any) ([]string, bool) {
	list, ok := val.([]any)
	if !ok {
		return nil, false
	}
	out := make([]string, 0, len(list))
	for _, item := range list {
		s, ok := item.(string)
		if !ok {
			return nil, false
		}
		out = append(out, s)
	}
	return out, true
}

func count(val any) (int, bool) {
	num, ok := val.(json.Number)
	if !ok {
		return 0, false
	}
	// By value, so 1.0 and 1e1 count as the integers they are.
	rat, ok := toRat(num)
	if !ok || !rat.IsInt() || rat.Sign() < 0 || !rat.Num().IsInt64() || rat.Num().Int64() > math.MaxInt {
		return 0, false
	}
	return int(rat.Num().Int64()), true
}

// measure reads a JSON number's text: whether it is zero, else its significant digits and its exponent in scientific notation.
func measure(text string) (zero bool, digits string, exponent int64) {
	text = strings.TrimPrefix(text, "-")
	mantissa, exp, _ := strings.Cut(strings.ToLower(text), "e")
	whole, fraction, _ := strings.Cut(mantissa, ".")
	all := whole + fraction
	digits = strings.Trim(all, "0")
	if digits == "" {
		return true, "", 0
	}
	// Saturates far beyond the range and far below overflow, however many digits the exponent has.
	negative := strings.HasPrefix(exp, "-")
	for _, c := range strings.TrimLeft(exp, "+-") {
		if exponent < 1<<58 {
			exponent = exponent*10 + int64(c-'0')
		}
	}
	if negative {
		exponent = -exponent
	}
	first := len(all) - len(strings.TrimLeft(all, "0"))
	return false, digits, exponent + int64(len(whole)-1-first)
}

// inRange is decided from the text alone, so two spellings of one value get one verdict and nothing is expanded.
func inRange(text string) bool {
	zero, digits, exponent := measure(text)
	return zero || (len(digits) <= maxDigits && exponent >= -maxExponent && exponent <= maxExponent)
}

// Exact arithmetic: 1.0 is an integer and 0.1 compares as written, not as a float.
func toRat(n json.Number) (*big.Rat, bool) {
	zero, digits, exponent := measure(n.String())
	if zero {
		return new(big.Rat), true
	}
	if len(digits) > maxDigits || exponent < -maxExponent || exponent > maxExponent {
		return nil, false
	}
	// From the normalised spelling: the cost is bounded by the range, not by how the number was written.
	text := digits + "e" + strconv.FormatInt(exponent-int64(len(digits)-1), 10)
	if strings.HasPrefix(n.String(), "-") {
		text = "-" + text
	}
	return new(big.Rat).SetString(text)
}

func isInteger(n json.Number) bool {
	if !strings.ContainsAny(n.String(), ".eE") {
		return true
	}
	rat, ok := toRat(n)
	return ok && rat.IsInt()
}

func equal(a, b any) bool {
	switch x := a.(type) {
	case nil:
		return b == nil
	case bool:
		y, ok := b.(bool)
		return ok && x == y
	case string:
		y, ok := b.(string)
		return ok && x == y
	case json.Number:
		y, ok := b.(json.Number)
		if !ok {
			return false
		}
		if x == y {
			return true
		}
		rx, okx := toRat(x)
		ry, oky := toRat(y)
		return okx && oky && rx.Cmp(ry) == 0
	case []any:
		y, ok := b.([]any)
		if !ok || len(x) != len(y) {
			return false
		}
		for i := range x {
			if !equal(x[i], y[i]) {
				return false
			}
		}
		return true
	case map[string]any:
		y, ok := b.(map[string]any)
		if !ok || len(x) != len(y) {
			return false
		}
		for key, xv := range x {
			yv, ok := y[key]
			if !ok || !equal(xv, yv) {
				return false
			}
		}
		return true
	}
	return false
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for key := range m {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	return keys
}

func where(ptr string) string {
	if ptr == "" {
		return "schema"
	}
	return "schema " + ptr
}

func escapePointer(name string) string {
	return strings.NewReplacer("~", "~0", "/", "~1").Replace(name)
}

func childPath(path, name string) string {
	if isIdentifier(name) {
		return path + "." + name
	}
	return path + "[" + strconv.Quote(name) + "]"
}

func isIdentifier(name string) bool {
	if name == "" {
		return false
	}
	for i, r := range name {
		letter := r == '_' || (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z')
		if !letter && (i == 0 || r < '0' || r > '9') {
			return false
		}
	}
	return true
}
